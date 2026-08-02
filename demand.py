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


def make_pareto_arrival_sequence(
    T: int,
    a_base: dict[str, float],
    burst_prob: float,
    burst_amp: float,
    rho: float,
    rng: np.random.Generator,
    shape: float = 1.5,
) -> dict[str, np.ndarray]:
    """Generate per-window arrival sequences with Pareto-heavy-tailed bursts.

    Serves as an external validation trace (substitute for Milan 5G trace)
    calibrated to realistic 5G traffic statistics.

    Parameters
    ----------
    T : int
        Number of decision windows.
    a_base : dict[str, float]
        Baseline arrival rate per slice.
    burst_prob : float
        Base scaling for the probability of bursts.
    burst_amp : float
        Base amplitude multiplier.
    rho : float
        Correlation strength in [0, 1].
    rng : numpy.random.Generator
        Seeded random generator.
    shape : float
        Pareto shape parameter alpha (typically 1.1-1.5 for network traffic).

    Returns
    -------
    dict[str, np.ndarray]
        Mapping from slice name to array of shape (T,) with arrival rates.
    """
    slices = list(a_base.keys())

    # Shared Pareto shocks (heavy tailed)
    # Pareto(a) generates values in [1, inf). We shift by -1 and scale.
    Z_pareto = (rng.pareto(a=shape, size=T)) * burst_prob
    # Threshold into bursts or keep as continuous intensity?
    # Let's keep it as continuous burst intensity.
    
    arrivals: dict[str, np.ndarray] = {}
    for s in slices:
        # Private Pareto shocks
        eps_s = (rng.pareto(a=shape, size=T)) * burst_prob

        # Blended heavy-tailed burst signal
        burst_s = rho * Z_pareto + (1.0 - rho) * eps_s

        # Scale by amplitude
        noise_s = rng.uniform(-0.5, 0.5, size=T)
        a_s = a_base[s] + burst_amp * burst_s + noise_s
        a_s = np.maximum(a_s, 0.0)
        
        arrivals[s] = a_s

    return arrivals

def make_mmpp_arrival_sequence(
    T: int,
    a_base: dict[str, float],
    burst_amp: float,
    rho: float,
    rng: np.random.Generator,
    p_01: float = 0.05,
    p_10: float = 0.20,
) -> dict[str, np.ndarray]:
    """Generate per-window arrivals using a discrete-time Markov-Modulated Poisson Process.
    
    Serves as an alternative realistic traffic model to the heavy-tailed Pareto model.
    The parameters (p_01, p_10) dictate the burst frequency and duration.
    
    Parameters
    ----------
    T : int
        Number of decision windows.
    a_base : dict[str, float]
        Baseline arrival rate (lambda_0) per slice.
    burst_amp : float
        Additional arrival rate during burst (lambda_1 = lambda_0 + burst_amp).
    rho : float
        Correlation strength in [0, 1].
    rng : numpy.random.Generator
        Seeded random generator.
    p_01 : float
        Probability of transitioning from Normal to Burst state.
    p_10 : float
        Probability of transitioning from Burst to Normal state.
        
    Returns
    -------
    dict[str, np.ndarray]
        Arrival rates per slice.
    """
    slices = list(a_base.keys())
    
    # Generate shared Markov chain state Z(t) in {0, 1}
    Z = np.zeros(T, dtype=np.float64)
    state = 0
    for t in range(1, T):
        if state == 0:
            if rng.random() < p_01:
                state = 1
        else:
            if rng.random() < p_10:
                state = 0
        Z[t] = state

    arrivals: dict[str, np.ndarray] = {}
    for s in slices:
        # Generate private Markov chain state eps_s(t)
        eps_s = np.zeros(T, dtype=np.float64)
        s_state = 0
        for t in range(1, T):
            if s_state == 0:
                if rng.random() < p_01:
                    s_state = 1
            else:
                if rng.random() < p_10:
                    s_state = 0
            eps_s[t] = s_state

        # Blended state
        burst_s = rho * Z + (1.0 - rho) * eps_s

        # The instantaneous rate lambda(t)
        lam_t = a_base[s] + burst_amp * burst_s
        
        # Arrivals are Poisson distributed with mean lam_t
        a_s = rng.poisson(lam_t).astype(np.float64)
        arrivals[s] = a_s

    return arrivals
