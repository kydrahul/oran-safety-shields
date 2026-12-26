"""Overshoot-severity helpers for the V1 public-release analyses.

These helpers are additive: they do not alter the original simulator or its
violation definition.  A budget violation occurs when the pre-MAC allocation
sum exceeds ``B`` by more than ``BUDGET_TOL`` (matching ``metrics.py``).

For a violating window with proposed allocation vector ``b``:

    S          = sum_s b_s
    overshoot  = S - B
    norm_over  = (S - B) / B
    f          = B / S                  (MAC proportional scaling factor)
    Delta L_s  = L_s(scaled) - L_s(ideal)  for each slice s

The incremental latency definition matches ``experiment.py`` / the paper:
``L_ideal`` is computed from the unscaled proposal ``b`` and ``L`` from the
proportionally scaled execution allocation ``b_exec = f * b``.
"""

from __future__ import annotations

DELTA_MS = 10.0  # one decision window = 10 ms (paper Section III-A)
BUDGET_TOL = 1e-9


def allocation_sum(allocation: dict[str, float]) -> float:
    """Return the aggregate proposed allocation sum_s b_s."""
    return float(sum(float(v) for v in allocation.values()))


def violation_metrics(
    allocation: dict[str, float],
    B: float,
    *,
    budget_tol: float = BUDGET_TOL,
) -> dict:
    """Compute violation flag and overshoot severity for one window.

    ``mac_scaling_factor`` is set to 1.0 when no violation occurs, matching
    the simulator's no-scale execution branch; for violating windows it is
    exactly ``B / sum(b)``.
    """
    total = allocation_sum(allocation)
    violation = bool(total > B + budget_tol)
    abs_overshoot = max(total - B, 0.0) if violation else 0.0
    norm_overshoot = abs_overshoot / B if B > 0 else float("nan")
    scaling = (B / total) if (violation and total > 0.0) else 1.0
    return {
        "allocated_prbs": total,
        "violation": violation,
        "abs_overshoot": float(abs_overshoot),
        "norm_overshoot": float(norm_overshoot),
        "mac_scaling_factor": float(scaling),
    }


def worse_penalised_slice(delta_l: dict[str, float], *, tie_tol: float = 1e-4) -> str:
    """Return the slice with the largest incremental latency penalty.

    Ties within ``tie_tol`` are labelled ``"equal"``.  This mirrors the
    penalty-direction rule in ``metrics.RunMetrics.record_step`` exactly.
    """
    max_p = max(delta_l.values())
    worst = [s for s, p in delta_l.items() if max_p - p <= tie_tol]
    return worst[0] if len(worst) == 1 else "equal"
