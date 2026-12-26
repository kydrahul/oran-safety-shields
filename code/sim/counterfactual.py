"""Paired counterfactual attribution for the factored (per-agent) shield.

Three cross-slice information scenarios are evaluated on the *same* baseline
trajectory (same arrivals, queues, own-demand observation, greedy q_s/k_s
proposals and random seed).  Only the cross-slice demand timestamp used in the
factored cap changes:

* ``lag2_original`` (C): own d_s(t-1), cross d_{-s}(t-2)  -- paper shield.
* ``lag1``          (B): own d_s(t-1), cross d_{-s}(t-1)  -- matched lag-1.
* ``current``       (A): own d_s(t-1), cross d_{-s}(t)    -- current cross.

With two slices, the caps in scenario B use the same demand timestamp for own
and cross terms, so their sum is identically B.  Because each local proposal
is capped by its local cap, scenario B can never exceed B; its zero violation
rate is a structural identity, not an empirical finding.

Attribution of an original (scenario C) violating window uses the paired
current-cross counterfactual A, with overshoots O_C and O_A:

* ``no_violation``      -- no original violation (O_C = 0).
* ``stale_cross_only``  -- O_C > 0 and O_A = 0: the violation disappears when
  current cross-slice demand replaces the two-window-old estimate.
* ``own_demand_only``   -- O_C > 0, O_A > 0 and O_A >= O_C: the violation
  persists under current cross information and the residual overshoot is at
  least as large as the original overshoot.
* ``combined``          -- O_C > 0 and 0 < O_A < O_C: the violation persists,
  but current cross information reduces the overshoot; both the own-demand
  residual (O_A) and the stale-cross increment (O_C - O_A) are positive.

The three violation-bearing categories form an exhaustive, disjoint partition
of original violating windows.  The split between ``own_demand_only`` and
``combined`` uses the paired overshoot magnitude, not merely the binary
violation indicator.
"""

from __future__ import annotations

from policy import compute_per_agent_caps

SCENARIOS = ("lag2_original", "lag1", "current")
CATEGORIES = ("no_violation", "stale_cross_only", "own_demand_only", "combined")


def cap_scenarios(
    d_prev: dict[str, float],
    d_prev2: dict[str, float],
    d_curr: dict[str, float],
    k: dict[str, float],
    B: float,
) -> dict[str, dict[str, float]]:
    """Return factored caps for the three paired cross-slice scenarios.

    Own demand is always d_prev = d_s(t-1), as in the paper's factored shield.
    """
    return {
        "lag2_original": compute_per_agent_caps(d_prev, d_prev2, k, B),
        "lag1": compute_per_agent_caps(d_prev, d_prev, k, B),
        "current": compute_per_agent_caps(d_prev, d_curr, k, B),
    }


def classify_original_violation(
    overshoot_lag2: float,
    overshoot_lag1: float,
    overshoot_current: float,
    *,
    budget_tol: float = 1e-9,
) -> str:
    """Classify one window using paired absolute overshoots (PRB units).

    Overshoot inputs are non-negative absolute overshoots, with 0.0 for a
    non-violating window.  ``overshoot_lag1`` is accepted for completeness and
    sanity checks; scenario B is zero by construction for the two-slice cap.
    """
    if overshoot_lag2 <= budget_tol:
        return "no_violation"
    if overshoot_current <= budget_tol:
        return "stale_cross_only"
    if overshoot_current >= overshoot_lag2 - budget_tol:
        return "own_demand_only"
    return "combined"
