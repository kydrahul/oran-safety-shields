"""Synthetic trace-informed demand / arrival generator.

Arrival model (per decision window t, per slice s):

    Z(t)       ~ Bernoulli(burst_prob)           # shared shock
    eps_s(t)   ~ Bernoulli(burst_prob)           # private shock (independent per slice)
    burst_s(t) = rho * Z(t) + (1 - rho) * eps_s(t)
    noise_s(t) ~ Uniform(-0.5, 0.5)             # small jitter
    a_s(t)     = a_base_s + burst_amp * burst_s(t) + noise_s(t)

When rho = 1 bursts are perfectly correlated across slices (both fire on the
shared shock).  When rho = 0 bursts are fully independent.  Intermediate values
interpolate.  The output is a *continuous* arrival rate (not integer packets)
because the queue recurrence operates on continuous quantities.
"""

from __future__ import annotations

import numpy as np


def make_arrival_sequence(
    T: int,
    a_base: dict[str, float],
    burst_prob: float,
    burst_amp: float,
    rho: float,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """Generate per-window arrival sequences for all slices.

    Parameters
    ----------
    T : int
        Number of decision windows.
    a_base : dict[str, float]
        Baseline arrival rate per slice, e.g. {"vr": 4.0, "embb": 3.0}.
    burst_prob : float
        Probability of each Bernoulli shock firing (shared and private).
    burst_amp : float
        Amplitude added to baseline when a burst is active.
    rho : float
        Correlation strength in [0, 1].  0 = independent, 1 = fully correlated.
    rng : numpy.random.Generator
        Seeded random generator for reproducibility.

    Returns
    -------
    dict[str, np.ndarray]
        Mapping from slice name to array of shape (T,) with arrival rates.
    """
    if not 0.0 <= rho <= 1.0:
        raise ValueError(f"rho must be in [0, 1], got {rho}")

    slices = list(a_base.keys())

    # Shared shock — same across all slices
    Z = rng.binomial(n=1, p=burst_prob, size=T).astype(np.float64)

    arrivals: dict[str, np.ndarray] = {}
    for s in slices:
        # Independent private shock for this slice
        eps_s = rng.binomial(n=1, p=burst_prob, size=T).astype(np.float64)

        # Blended burst signal
        burst_s = rho * Z + (1.0 - rho) * eps_s

        # Small jitter
        noise_s = rng.uniform(-0.5, 0.5, size=T)

        # Final arrival rate (floored at 0 to prevent negative arrivals)
        a_s = a_base[s] + burst_amp * burst_s + noise_s
        a_s = np.maximum(a_s, 0.0)

        arrivals[s] = a_s

    return arrivals
