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


def primal_dual_shield(
    b_proposed: dict[str, float],
    B: float,
    b_min: dict[str, float],
    b_max: dict[str, float],
    max_iters: int = 100,
    step_size: float = 0.05,
    tol: float = 1e-4,
) -> tuple[dict[str, float], dict]:
    """Primal-Dual Distributed Shield.
    
    Implements standard dual decomposition with gradient ascent (e.g., Chang et al.).
    Solves: min ||b - b_proposed||^2 s.t. sum(b) <= B, b_min <= b <= b_max.
    
    Each slice locally solves: b_s(lambda) = clip(b_proposed_s - lambda, b_min_s, b_max_s)
    Central coordinator updates: lambda = max(0, lambda + step_size * (sum(b_s) - B))
    
    Parameters
    ----------
    b_proposed : dict[str, float]
        Centralized proposed allocation.
    B : float
        Global resource budget.
    b_min : dict[str, float]
        Lower bounds per slice.
    b_max : dict[str, float]
        Upper bounds per slice.
    max_iters : int
        Maximum iterations for gradient ascent.
    step_size : float
        Step size (learning rate) for the dual update.
    tol : float
        Tolerance for the dual update stopping criterion.
        
    Returns
    -------
    tuple[dict[str, float], dict]
        (b_optimal, info)
    """
    slices = list(b_proposed.keys())
    lam = 0.0
    b_opt = {}
    history = []
    
    for i in range(max_iters):
        b_sum = 0.0
        for s in slices:
            b_s = b_proposed[s] - lam
            b_s = max(b_min[s], min(b_s, b_max[s]))
            b_opt[s] = b_s
            b_sum += b_s
            
        history.append((lam, b_sum))
        
        lam_next = max(0.0, lam + step_size * (b_sum - B))
        
        if abs(lam_next - lam) < tol:
            lam = lam_next
            break
            
        lam = lam_next
        
    intervened = False
    for s in slices:
        if abs(b_opt.get(s, 0.0) - b_proposed.get(s, 0.0)) > 1e-6:
            intervened = True
            break
            
    info = {
        "intervened": intervened,
        "iterations": len(history),
        "lam_final": lam,
        "history": history,
    }
    return b_opt, info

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

    # Numerical cleanup: OSQP's termination tolerance can leave the sum
    # slightly above B. Enforce feasibility exactly so the shield's safety
    # guarantee is not an artefact of solver tolerance.
    for i, s in enumerate(slices):
        result[s] = max(float(lb[i]), min(result[s], float(ub[i])))
    total = sum(result.values())
    if total > B:
        scale = B / total
        result = {s: result[s] * scale for s in slices}

    # Check if the shield actually changed anything (within tolerance)
    intervened = not np.allclose(b_opt, b_tilde, atol=1e-6)

    return result, {"intervened": intervened, "infeasible": False}

def consensus_shield(
    queues: dict[str, float],
    k: dict[str, float],
    caps: dict[str, float],
) -> tuple[dict[str, float], dict]:
    """Lightweight 2-step consensus shield.
    
    Each slice requests q_s / k_s and is bounded by a consensus cap computed
    using neighbor's 1-step delayed EWMA.
    """
    b = {}
    for s in queues:
        greedy_request = queues[s] / k[s] if k[s] > 0 else 0.0
        b[s] = min(greedy_request, caps[s])
        b[s] = max(b[s], 0.0)

    info = {
        "intervened": True,
        "caps": caps,
        "per_slice_proposals": dict(b),
    }
    return b, info
