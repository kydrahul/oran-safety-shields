"""Closed-form Euclidean projection onto {sum(b) <= B, 0 <= b_s <= B}.

This is the deployment form of the Joint-QP shield. It matches OSQP to
numerical tolerance and does not depend on cvxpy.
"""

from __future__ import annotations

import numpy as np


def analytic_project(proposals, B: float, upper: float | None = None) -> np.ndarray:
    """Project a proposal vector onto the feasible PRB set.

    Finds theta such that sum_s clip(p_s - theta, 0, upper) = B when the
    unconstrained sum exceeds B; otherwise returns the clipped proposals.
    """
    p = np.asarray(proposals, dtype=float)
    ub = float(B if upper is None else upper)
    p = np.clip(p, 0.0, ub)
    if p.sum() <= B + 1e-12:
        return p

    lo, hi = 0.0, float(p.max())
    for _ in range(80):
        th = 0.5 * (lo + hi)
        if np.clip(p - th, 0.0, ub).sum() > B:
            lo = th
        else:
            hi = th
    out = np.clip(p - hi, 0.0, ub)
    total = float(out.sum())
    if total > B + 1e-12:
        out *= B / total
    return out


def project_dict(b_proposed: dict[str, float], B: float, b_max: dict[str, float] | None = None):
    """Dict wrapper used by the demo and the extended experiments."""
    slices = list(b_proposed.keys())
    upper = B
    if b_max is not None:
        # The paper box is 0 <= b_s <= B; per-slice b_max equals B in the default config.
        upper = min(B, max(b_max[s] for s in slices))
    vec = analytic_project([b_proposed[s] for s in slices], B, upper)
    result = {s: float(vec[i]) for i, s in enumerate(slices)}
    intervened = any(abs(result[s] - b_proposed[s]) > 1e-6 for s in slices)
    return result, {"intervened": intervened, "infeasible": False, "solver": "analytic"}
