"""Queue dynamics, service rate, and latency computation.

These functions operate on individual slices and have NO awareness of the
global budget B. They accept any allocation value and compute the resulting
queue evolution. Budget violation detection is the job of metrics.py.
"""

from __future__ import annotations


def service_rate(b_s: float, k_s: float) -> float:
    """Compute service rate for a slice.

    Parameters
    ----------
    b_s : float
        Resource allocation for this slice (may be any non-negative value).
    k_s : float
        Service-rate coefficient for this slice (mu_s = k_s * b_s).

    Returns
    -------
    float
        Service rate mu_s.  Returns 0 if b_s <= 0.
    """
    if b_s <= 0.0:
        return 0.0
    return k_s * b_s


def step_queue(
    q: float, arrival: float, mu: float, q_max: float
) -> float:
    """Advance the queue by one decision window.

    q(t+1) = clamp( max(0, q + a - mu), 0, q_max )

    Parameters
    ----------
    q : float
        Current queue length.
    arrival : float
        Arrivals (demand) in this window.
    mu : float
        Service rate in this window.
    q_max : float
        Maximum queue capacity (clamp, not drop).

    Returns
    -------
    float
        Updated queue length, in [0, q_max].
    """
    q_next = q + arrival - mu
    if q_next < 0.0:
        q_next = 0.0
    if q_next > q_max:
        q_next = q_max
    return q_next


def latency(q: float, mu: float, eps: float = 1e-6) -> float:
    """Compute instantaneous latency for a slice.

    L = q / max(mu, eps)

    The eps floor prevents division by zero when no resources are allocated.

    Parameters
    ----------
    q : float
        Current queue length.
    mu : float
        Current service rate.
    eps : float
        Small constant to prevent division by zero.

    Returns
    -------
    float
        Latency value.
    """
    return q / max(mu, eps)
