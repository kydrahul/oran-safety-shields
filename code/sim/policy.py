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
    k: dict[str, float],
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
    # Convert demand to required PRBs
    prb_demands = {s: demands_prev[s] / k[s] if k[s] > 0 else 0.0 for s in slices}
    total_prb_demand = sum(prb_demands.values())

    if total_prb_demand <= 0.0:
        # Equal split fallback
        share = B / len(slices)
        return {s: share for s in slices}

    return {s: B * prb_demands[s] / total_prb_demand for s in slices}


def compute_per_agent_caps(
    demands_prev: dict[str, float],
    demands_prev2: dict[str, float],
    k: dict[str, float],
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

    caps = {}
    for s in slices:
        d_own_prb = demands_prev[s] / k[s] if k[s] > 0 else 0.0
        d_cross_prb_sum = sum(demands_prev2[o] / k[o] if k[o] > 0 else 0.0 for o in slices if o != s)

        denom = d_own_prb + d_cross_prb_sum
        if denom <= 0.0:
            # Both zero -> equal split
            caps[s] = B / len(slices)
        else:
            caps[s] = B * d_own_prb / denom

    return caps


def compute_delay_aware_caps(
    demands_prev: dict[str, float],
    demands_prev2: dict[str, float],
    demands_prev3: dict[str, float],
    k: dict[str, float],
    B: float,
) -> dict[str, float]:
    """Factored caps that predict the missing cross-slice window.

    Own demand stays at lag 1. Cross-slice demand is still unavailable at
    lag 1, so each agent extrapolates it from the two stale samples it
    already holds:

        d_hat_{-s}(t-1) = max(0, d_{-s}(t-2) + (d_{-s}(t-2) - d_{-s}(t-3)))

    The cap then uses the same share rule as the paper shield. No slice
    reads another slice's current proposal, so the shield remains factored.
    """
    slices = list(demands_prev.keys())
    caps = {}
    for s in slices:
        d_own_prb = demands_prev[s] / k[s] if k[s] > 0 else 0.0
        d_cross_prb_sum = 0.0
        for o in slices:
            if o == s:
                continue
            predicted = demands_prev2[o] + (demands_prev2[o] - demands_prev3[o])
            predicted = max(0.0, predicted)
            d_cross_prb_sum += predicted / k[o] if k[o] > 0 else 0.0
        denom = d_own_prb + d_cross_prb_sum
        caps[s] = (B / len(slices)) if denom <= 0.0 else B * d_own_prb / denom
    return caps


def compute_margin_caps(
    demands_prev: dict[str, float],
    demands_prev2: dict[str, float],
    k: dict[str, float],
    B: float,
    margin: float,
) -> dict[str, float]:
    """Factored caps that reserve a fixed burst margin on stale cross demand.

    Cross-slice demand is inflated by ``margin`` arrival units before the
    share rule. The margin is a worst-case stand-in for one missed burst,
    not a fresh observation of the other slice.
    """
    slices = list(demands_prev.keys())
    caps = {}
    for s in slices:
        d_own_prb = demands_prev[s] / k[s] if k[s] > 0 else 0.0
        d_cross_prb_sum = 0.0
        for o in slices:
            if o == s:
                continue
            inflated = max(0.0, demands_prev2[o] + margin)
            d_cross_prb_sum += inflated / k[o] if k[o] > 0 else 0.0
        denom = d_own_prb + d_cross_prb_sum
        caps[s] = (B / len(slices)) if denom <= 0.0 else B * d_own_prb / denom
    return caps


def compute_peak_hold_caps(
    demands_prev: dict[str, float],
    demands_prev2: dict[str, float],
    demands_prev3: dict[str, float],
    k: dict[str, float],
    B: float,
) -> dict[str, float]:
    """Factored caps that hold the larger of the two stale cross-slice samples.

    A drop in the oldest sample is not trusted. The shield never reads the
    other slice's current proposal.
    """
    slices = list(demands_prev.keys())
    caps = {}
    for s in slices:
        d_own_prb = demands_prev[s] / k[s] if k[s] > 0 else 0.0
        d_cross_prb_sum = 0.0
        for o in slices:
            if o == s:
                continue
            held = max(demands_prev2[o], demands_prev3[o])
            d_cross_prb_sum += held / k[o] if k[o] > 0 else 0.0
        denom = d_own_prb + d_cross_prb_sum
        caps[s] = (B / len(slices)) if denom <= 0.0 else B * d_own_prb / denom
    return caps


def compute_uptrend_caps(
    demands_prev: dict[str, float],
    demands_prev2: dict[str, float],
    demands_prev3: dict[str, float],
    k: dict[str, float],
    B: float,
) -> dict[str, float]:
    """Factored caps that extrapolate cross-slice demand only when it is rising.

    Downward extrapolation is refused, because a predicted drop would raise
    the local cap and can increase budget overshoot.
    """
    slices = list(demands_prev.keys())
    caps = {}
    for s in slices:
        d_own_prb = demands_prev[s] / k[s] if k[s] > 0 else 0.0
        d_cross_prb_sum = 0.0
        for o in slices:
            if o == s:
                continue
            rise = max(0.0, demands_prev2[o] - demands_prev3[o])
            predicted = demands_prev2[o] + rise
            d_cross_prb_sum += predicted / k[o] if k[o] > 0 else 0.0
        denom = d_own_prb + d_cross_prb_sum
        caps[s] = (B / len(slices)) if denom <= 0.0 else B * d_own_prb / denom
    return caps


def compute_symmetric_caps(
    demands: dict[str, float],
    k: dict[str, float],
    B: float,
) -> dict[str, float]:
    """Symmetric (same-lag) caps: every slice uses the same fresh demand snapshot.

    This is the ablation control for the paper's claim that the *asymmetric*
    lag (own t-1, cross t-2) is what creates budget violations. With symmetric
    information the caps sum to exactly B, so no MAC-scale-down is needed.
    """
    slices = list(demands.keys())
    own = {s: demands[s] / k[s] if k[s] > 0 else 0.0 for s in slices}
    total = sum(own.values())
    if total <= 0.0:
        return {s: B / len(slices) for s in slices}
    return {s: B * own[s] / total for s in slices}


def compute_ewma_caps(
    d_ewma: dict[str, float],
    d_cross_prev: dict[str, float],
    k: dict[str, float],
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

    caps = {}
    for s in slices:
        d_own_prb = d_ewma[s] / k[s] if k[s] > 0 else 0.0
        d_cross_prb_sum = sum(d_cross_prev[o] / k[o] if k[o] > 0 else 0.0 for o in slices if o != s)

        denom = d_own_prb + d_cross_prb_sum
        if denom <= 0.0:
            caps[s] = B / len(slices)
        else:
            caps[s] = B * d_own_prb / denom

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

def compute_consensus_caps(
    d_ewma_prev: dict[str, float],
    k: dict[str, float],
    B: float,
) -> dict[str, float]:
    """Compute the consensus safety cap for each slice.
    
    Inputs:
        d_ewma_prev: dict {slice_id: ewma_estimate_at_t_minus_1} in demand units
        k: dict {slice_id: spectral_efficiency} (dimensionless)
        B: total budget in PRBs
    Returns:
        caps: dict {slice_id: max_PRBs_available}
    """
    slices = list(d_ewma_prev.keys())
    caps = {}
    for i in slices:
        other_demand_prbs = sum(d_ewma_prev[j] / k[j] if k[j] > 0 else 0.0 for j in slices if j != i)
        caps[i] = max(0.0, B - other_demand_prbs)
    return caps
