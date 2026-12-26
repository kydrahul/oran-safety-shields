"""Seed-level bootstrap confidence intervals for V1 analyses.

The simulation produces repeated measures within each seed (``T`` temporally
correlated decision windows).  Treating windows as independent observations
would understate uncertainty, so all intervals in the V1 release resample at
the seed level:

* Mean intervals use the per-seed values and resample seeds with replacement.
* Ratio intervals (e.g. pooled eMBB-worse fraction or mean overshoot among
  violating windows) resample seeds and recompute the ratio of summed
  numerators over summed denominators.

The point estimate is always computed from the observed sample; bootstrap
replicates are only used for the percentile confidence interval and SE.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

DEFAULT_N_BOOT = 10_000
DEFAULT_ALPHA = 0.05
DEFAULT_BOOTSTRAP_SEED = 20_261_224


def _as_float_array(values: Sequence[float] | np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    return arr


def bootstrap_mean_ci(
    values: Sequence[float] | np.ndarray,
    *,
    n_boot: int = DEFAULT_N_BOOT,
    alpha: float = DEFAULT_ALPHA,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    name: str = "values",
) -> dict:
    """Percentile bootstrap CI for the mean of seed-level observations."""
    arr = _as_float_array(values, name)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    n = arr.size
    point = float(np.mean(arr))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boot = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return {
        "point": point,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "se": float(np.std(boot, ddof=1)),
        "n_obs": int(n),
        "n_boot": int(n_boot),
        "alpha": float(alpha),
        "bootstrap_seed": int(seed),
    }


def bootstrap_ratio_ci(
    numerators: Sequence[float] | np.ndarray,
    denominators: Sequence[float] | np.ndarray,
    *,
    n_boot: int = DEFAULT_N_BOOT,
    alpha: float = DEFAULT_ALPHA,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    name: str = "ratio",
) -> dict:
    """Seed-level bootstrap CI for a pooled ratio ``sum(num) / sum(den)``.

    Use this for metrics defined over windows or events, e.g. mean overshoot
    conditional on a violating window or the event-pooled eMBB-worse share.
    Seeds are resampled as clusters; all windows belonging to a selected seed
    are retained together.
    """
    num = _as_float_array(numerators, f"{name} numerators")
    den = _as_float_array(denominators, f"{name} denominators")
    if num.shape != den.shape:
        raise ValueError(f"{name}: numerators and denominators must have the same length")
    if not (np.all(np.isfinite(num)) and np.all(np.isfinite(den))):
        raise ValueError(f"{name} contains non-finite values")
    if np.any(den < 0.0):
        raise ValueError(f"{name}: denominators must be non-negative")

    total_den = float(np.sum(den))
    n = num.size
    if total_den <= 0.0:
        return {
            "point": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "se": float("nan"),
            "n_obs": int(n),
            "n_boot": int(n_boot),
            "alpha": float(alpha),
            "bootstrap_seed": int(seed),
            "defined": False,
        }

    point = float(np.sum(num) / total_den)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boot_num = num[idx].sum(axis=1)
    boot_den = den[idx].sum(axis=1)
    valid = boot_den > 0.0
    if not np.any(valid):
        raise ValueError(f"{name}: no bootstrap replicate has a positive denominator")
    lo, hi = np.percentile(boot_num[valid] / boot_den[valid], [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    # Keep SE on a consistent denominator scale when some replicates are empty.
    boot_values = np.full(int(n_boot), np.nan, dtype=float)
    boot_values[valid] = boot_num[valid] / boot_den[valid]
    se = float(np.nanstd(boot_values, ddof=1)) if np.count_nonzero(valid) > 1 else float("nan")
    return {
        "point": point,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "se": se,
        "n_obs": int(n),
        "n_boot": int(n_boot),
        "alpha": float(alpha),
        "bootstrap_seed": int(seed),
        "defined": True,
    }
