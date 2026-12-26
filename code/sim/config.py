"""Simulation configuration for safe O-RAN network slicing shield experiment."""

from dataclasses import dataclass, field


@dataclass
class SimConfig:
    """All tuneable parameters for the simulation.

    Default values are the locked parameters agreed in the implementation plan.
    """

    # Global resource budget (abstract units)
    B: float = 10.0

    # Episode length in decision windows
    T: int = 200

    # Number of random seeds per condition
    n_seeds: int = 100

    # Service-rate coefficients: μ_s = k_s · b_s
    k: dict = field(default_factory=lambda: {"vr": 1.5, "embb": 1.0})

    # SLA latency caps per slice
    L_max: dict = field(default_factory=lambda: {"vr": 5.0, "embb": 20.0})

    # Queue capacity (clamp, not drop)
    q_max: float = 100.0

    # Burst correlation strength (overridden per experimental condition)
    rho: float = 0.8

    # Burst probability (Bernoulli)
    burst_prob: float = 0.15

    # Burst amplitude added on top of baseline arrivals
    burst_amp: float = 6.0

    # Baseline per-window arrival rates
    a_base: dict = field(default_factory=lambda: {"vr": 4.0, "embb": 3.0})

    # QP lower bounds per slice
    b_min: dict = field(default_factory=lambda: {"vr": 0.0, "embb": 0.0})

    # QP upper bounds per slice
    b_max: dict = field(default_factory=lambda: {"vr": 10.0, "embb": 10.0})

    # EWMA smoothing factor for the EWMA-based independent shield
    ewma_alpha: float = 0.3
    
    # MAC Scheduler type: "proportional", "max_min", "weighted_pf", "priority"
    mac_scheduler: str = "proportional"
    
    # Priority order for strict priority scheduling (first is highest priority)
    priority_order: list[str] = field(default_factory=lambda: ["vr", "embb"])
    
    # Weights for weighted proportional fair
    mac_weights: dict = field(default_factory=lambda: {"vr": 1.0, "embb": 1.0})


def get_default_config() -> SimConfig:
    """Return a SimConfig with the locked default parameters."""
    return SimConfig()
