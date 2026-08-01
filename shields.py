"""Safety shields for O-RAN network slicing.

Three shield conditions:

1. no_shield         -- pass-through, no modification
2. per_agent_shield  -- independent greedy local proposals with per-agent caps
                        (Option A stale cross-estimate). Can violate global budget.
3. joint_qp_shield   -- joint QP projection onto the feasible set.
                        Guarantees global budget satisfaction by construction.
"""

from __future__ import annotations

import numpy as np

# cvxpy is imported lazily inside joint_qp_shield to allow the other
# shields to work even if cvxpy is not installed.


def no_shield(
    b_proposed: dict[str, float],
    **kwargs,
) -> tuple[dict[str, float], dict]:
    """Pass-through shield.  Executes the proposed allocation unchanged.

    Parameters
    ----------
    b_proposed : dict[str, float]
        Centralized proposed allocation, e.g. {"vr": 6.0, "embb": 4.0}.

    Returns
    -------
    tuple[dict[str, float], dict]
        (b_proposed, info) where info = {"intervened": False}.
    """
    return b_proposed, {"intervened": False}


def per_agent_shield(
    queues: dict[str, float],
    k: dict[str, float],
    caps: dict[str, float],
) -> tuple[dict[str, float], dict]:
    """Independent greedy local proposals with per-agent caps.

    Each slice independently computes:
        b_tilde_s = min( q_s / k_s,  B_s^max )

    There is NO coordination between slices.  The two proposals are
    assembled into a dict and returned as-is.  sum(b_tilde) may exceed B.
    This is intentional -- the environment will execute this allocation
    and the metrics logger will record any budget violation.

    Each agent's individual proposal always satisfies b_tilde_s <= cap_s
    (the local constraint is respected), but the sum of proposals may
    violate the global budget.

    Parameters
    ----------
    queues : dict[str, float]
        Current queue lengths, e.g. {"vr": 8.2, "embb": 6.1}.
    k : dict[str, float]
        Service-rate coefficients, e.g. {"vr": 1.5, "embb": 1.0}.
    caps : dict[str, float]
        Per-agent caps from compute_per_agent_caps(), e.g. {"vr": 5.8, "embb": 5.3}.

    Returns
    -------
    tuple[dict[str, float], dict]
        (b_proposed, info) where:
        - b_proposed: {"vr": b_vr, "embb": b_embb}
        - info: {
            "intervened": True,  (always True: this IS the proposal mechanism)
            "caps": caps,
            "per_slice_proposals": same as b_proposed (for logging clarity),
          }
    """
    b = {}
    for s in queues:
        # Greedy: request enough to serve the queue, capped at per-agent max
        greedy_request = queues[s] / k[s] if k[s] > 0 else 0.0
        b[s] = min(greedy_request, caps[s])
        # Floor at 0 (queue might be 0, cap might be negative in edge cases)
        b[s] = max(b[s], 0.0)

    info = {
        "intervened": True,
        "caps": caps,
        "per_slice_proposals": dict(b),
    }
    return b, info


def greedy_agent_shield(
    b_proposed: dict[str, float],
    caps: dict[str, float],
) -> tuple[dict[str, float], dict]:
    """Independent greedy local proposals capped by per-agent shields.

    Unlike `per_agent_shield` which calculates its own proposal `q/k`,
    this takes a pre-computed `b_proposed` from a slice manager (e.g. Greedy
    manager requesting full budget B) and caps it.

    Parameters
    ----------
    b_proposed : dict[str, float]
        The allocation requested by each agent.
    caps : dict[str, float]
        The max allocation allowed by the shield.

    Returns
    -------
    tuple[dict[str, float], dict]
        (b_capped, info)
    """
    b = {}
    for s in b_proposed:
        b[s] = min(b_proposed[s], caps[s])
        b[s] = max(b[s], 0.0)
        
    info = {
        "intervened": True,
        "caps": caps,
        "per_slice_proposals": dict(b),
    }
    return b, info


def joint_qp_shield(
    b_proposed: dict[str, float],
    B: float,
    b_min: dict[str, float],
    b_max: dict[str, float],
) -> tuple[dict[str, float], dict]:
    """Joint QP shield -- projects proposed allocation onto the feasible set.

    Solves:
        b* = argmin ||b - b_tilde||^2
        s.t.  sum(b_s) <= B
              b_min_s <= b_s <= b_max_s   for all s

    Uses cvxpy with the OSQP solver.

    If infeasible (e.g. sum(b_min) > B), falls back to equal split B/n
    and flags it.

    Parameters
    ----------
    b_proposed : dict[str, float]
        Centralized proposed allocation, e.g. {"vr": 6.0, "embb": 4.0}.
    B : float
        Global resource budget.
    b_min : dict[str, float]
        Lower bounds per slice, e.g. {"vr": 0.0, "embb": 0.0}.
    b_max : dict[str, float]
        Upper bounds per slice, e.g. {"vr": 10.0, "embb": 10.0}.

    Returns
    -------
    tuple[dict[str, float], dict]
        (b_optimal, info) where:
        - b_optimal: {"vr": b_vr, "embb": b_embb}
        - info: {
            "intervened": bool,    True if b* != b_tilde
            "infeasible": bool,    True if QP was infeasible
          }
    """
    import cvxpy as cp

    slices = list(b_proposed.keys())
    n = len(slices)

    # Build parameter vectors in deterministic order
    b_tilde = np.array([b_proposed[s] for s in slices])
    lb = np.array([b_min[s] for s in slices])
    ub = np.array([b_max[s] for s in slices])

    # Decision variable
    b = cp.Variable(n)

    # Objective: minimize ||b - b_tilde||^2
    objective = cp.Minimize(cp.sum_squares(b - b_tilde))

    # Constraints
    constraints = [
        cp.sum(b) <= B,       # global budget
        b >= lb,              # per-slice lower bounds
        b <= ub,              # per-slice upper bounds
    ]

    prob = cp.Problem(objective, constraints)
    prob.solve(solver=cp.OSQP, warm_start=True, verbose=False)

    if prob.status in (cp.INFEASIBLE, cp.INFEASIBLE_INACCURATE):
        # Fallback: equal split
        fallback = {s: B / n for s in slices}
        return fallback, {"intervened": True, "infeasible": True}

    b_opt = b.value
    result = {slices[i]: float(b_opt[i]) for i in range(n)}

    # Check if the shield actually changed anything (within tolerance)
    intervened = not np.allclose(b_opt, b_tilde, atol=1e-6)

    return result, {"intervened": intervened, "infeasible": False}
