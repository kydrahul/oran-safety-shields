"""Base policy and per-agent cap computation.

Two distinct proposal mechanisms live here:

1. `proportional_fair` -- centralized proportional-fair heuristic.
   Used ONLY by the no-shield and joint-QP conditions.

2. `compute_per_agent_caps` -- stale cross-estimate caps (Option A).
   Used ONLY by the per-agent condition.  Each agent knows its own demand
   from t-1 but only the OTHER agent's demand from t-2 (two-window lag,
   no EMA).  Under rapid demand shifts the two caps can sum to > B,
   which is the mechanism that produces budget violations.
"""

from __future__ import annotations


def proportional_fair(
    demands_prev: dict[str, float],
    B: float,
) -> dict[str, float]:
    """Centralized proportional-fair base allocation.

    b_tilde_s = B * d_s / sum(d)

    Falls back to equal split (B / n_slices) if all demands are zero
    (e.g. at t=0 before any demand is observed).

    Parameters
    ----------
    demands_prev : dict[str, float]
        Realized demand from the previous window, e.g. {"vr": 6.0, "embb": 4.0}.
    B : float
        Global resource budget.

    Returns
    -------
    dict[str, float]
        Proposed allocation per slice.  Always sums to exactly B.
    """
    slices = list(demands_prev.keys())
    total_demand = sum(demands_prev.values())

    if total_demand <= 0.0:
        # Equal split fallback
        share = B / len(slices)
        return {s: share for s in slices}

    return {s: B * demands_prev[s] / total_demand for s in slices}


def compute_per_agent_caps(
    demands_prev: dict[str, float],
    demands_prev2: dict[str, float],
    B: float,
) -> dict[str, float]:
    """Compute per-agent caps using stale cross-estimates (Option A).

    Each agent s computes its cap as:

        B_s^max = B * d_s(t-1) / ( d_s(t-1) + d_{-s}(t-2) )

    where d_s(t-1) is agent s's own demand from last window (fresh) and
    d_{-s}(t-2) is the OTHER agent's demand from two windows ago (stale).

    Under stable demand (d(t-1) == d(t-2)), the caps sum to exactly B.
    Under rapid demand shifts (e.g. correlated bursts), the caps can sum
    to MORE than B -- this is the mechanism that produces budget violations.

    Falls back to equal split (B/2 each) if both demands are zero at both
    time lags.

    Parameters
    ----------
    demands_prev : dict[str, float]
        Each agent's own demand from t-1, e.g. {"vr": d_vr(t-1), "embb": d_embb(t-1)}.
    demands_prev2 : dict[str, float]
        Demands from t-2, e.g. {"vr": d_vr(t-2), "embb": d_embb(t-2)}.
        Each agent uses the OTHER slice's value from this dict as its stale
        cross-estimate.
    B : float
        Global resource budget.

    Returns
    -------
    dict[str, float]
        Per-agent caps, e.g. {"vr": B_vr_max, "embb": B_embb_max}.
        These may sum to more or less than B.
    """
    slices = list(demands_prev.keys())
    assert len(slices) == 2, "Option A stale cross-estimate requires exactly 2 slices"

    caps = {}
    for s in slices:
        other = [o for o in slices if o != s][0]

        d_own = demands_prev[s]       # fresh: agent s's own demand from t-1
        d_cross = demands_prev2[other]  # stale: other agent's demand from t-2

        denom = d_own + d_cross
        if denom <= 0.0:
            # Both zero -> equal split
            caps[s] = B / len(slices)
        else:
            caps[s] = B * d_own / denom

    return caps


def compute_ewma_caps(
    d_ewma: dict[str, float],
    d_cross_prev: dict[str, float],
    B: float,
) -> dict[str, float]:
    """Compute per-agent caps using EWMA own-demand + 1-window stale cross-demand.

    Each agent s computes its cap as:

        B_s^max = B * d_ewma_s / ( d_ewma_s + d_{-s}(t-1) )

    where:
    - d_ewma_s is the EWMA-smoothed estimate of slice s's OWN demand (fresh).
    - d_{-s}(t-1) is the OTHER agent's demand from the PREVIOUS window (1-lag).

    This is a strictly better estimator than the 2-window stale cap
    (which uses d_{-s}(t-2)), but still factored: each agent has a different
    view of the other slice's demand because the EWMA of one's own demand
    diverges from the 1-window snapshot seen by the other during bursts.

    Parameters
    ----------
    d_ewma : dict[str, float]
        EWMA-smoothed own-demand estimates for each slice.
    d_cross_prev : dict[str, float]
        Raw demand from t-1, used as cross-slice estimate by the OTHER agent.
    B : float
        Global resource budget.

    Returns
    -------
    dict[str, float]
        Per-agent caps. May sum to more or less than B during transients.
    """
    slices = list(d_ewma.keys())
    assert len(slices) == 2, "EWMA cap requires exactly 2 slices"

    caps = {}
    for s in slices:
        other = [o for o in slices if o != s][0]

        d_own = d_ewma[s]             # fresh EWMA of own demand
        d_cross = d_cross_prev[other]  # 1-window stale cross-demand

        denom = d_own + d_cross
        if denom <= 0.0:
            caps[s] = B / len(slices)
        else:
            caps[s] = B * d_own / denom

    return caps


def greedy_manager(slices: list[str], B: float) -> dict[str, float]:
    """A naive greedy slice manager that always requests the maximum budget.

    Used to construct the Greedy+Shield baseline to prove that the slice
    manager policy (like EWMA-1 tracking q(t)) does useful work compared
    to a heuristic that simply demands as much as the shield allows.

    Parameters
    ----------
    slices : list[str]
        List of slice names.
    B : float
        Global resource budget.

    Returns
    -------
    dict[str, float]
        Allocation requesting the full budget B for every slice.
    """
    return {s: B for s in slices}

