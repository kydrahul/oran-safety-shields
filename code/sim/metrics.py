"""Per-run metric accumulator and summary statistics.

Records step-by-step data during a simulation episode and computes
aggregate metrics at the end.  Budget violation detection lives here
(not in dynamics.py, which is deliberately budget-unaware).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class RunMetrics:
    """Accumulates metrics for a single simulation episode.

    Call ``record_step`` once per decision window, then ``summary`` at
    the end to get the aggregate statistics.
    """

    budget_violations: int = 0
    sla_violations: dict = field(default_factory=dict)
    shield_interventions: int = 0
    qp_infeasibilities: int = 0
    total_service: dict = field(default_factory=dict)
    latencies: dict = field(default_factory=dict)
    allocations: dict = field(default_factory=dict)
    # Track penalty during budget violations
    slice_keys: list[str] = field(default_factory=lambda: ["vr", "embb"])
    penalty_counts: dict[str, int] = field(init=False)

    def __post_init__(self):
        self.penalty_counts = {"equal": 0}
        for s in self.slice_keys:
            self.penalty_counts[s] = 0
        self.delta_l_sum = 0.0
        self.delta_l_viol_sum = 0.0
    T: int = 0  # total windows recorded
    exec_sum: float = 0.0  # sum of executed budget over all windows
    B: float = 1.0  # global budget, set by the experiment loop

    def record_step(
        self,
        t: int,
        b: dict[str, float],
        q: dict[str, float],
        L: dict[str, float],
        mu: dict[str, float],
        L_max: dict[str, float],
        B: float,
        shield_info: dict,
        L_ideal: dict[str, float] | None = None,
        budget_tol: float = 1e-9,
    ) -> None:
        """Record one decision window.

        Parameters
        ----------
        t : int
            Current window index (for logging; not used in computation).
        b : dict[str, float]
            Executed allocation per slice.
        q : dict[str, float]
            Queue state *after* this step's update.
        L : dict[str, float]
            Latency computed this step (before queue update, from pre-step q).
        mu : dict[str, float]
            Service rate this step per slice.
        L_max : dict[str, float]
            SLA latency caps per slice.
        B : float
            Global resource budget.
        shield_info : dict
            Info dict returned by the shield function.
        L_ideal : dict[str, float] | None
            Latencies if the physical scale-down didn't happen (b was not clipped).
        budget_tol : float
            Floating-point tolerance for budget violation check.
        """
        self.T += 1

        # --- Budget violation and penalties ---
        b_sum = sum(b.values())
        is_violation = False
        if b_sum > B + budget_tol:
            self.budget_violations += 1
            is_violation = True
            
        if L_ideal is not None:
            d = sum(L[s] - L_ideal[s] for s in L) / len(L)
            self.delta_l_sum += d
            if is_violation:
                self.delta_l_viol_sum += d

        if is_violation and L_ideal is not None:
            # Slices within tie tolerance of the maximum penalty
            penalties = {s: L[s] - L_ideal[s] for s in L.keys()}
            max_p = max(penalties.values())
            worst_s = [s for s, p in penalties.items() if max_p - p <= 1e-4]
            
            if len(worst_s) == 1:
                self.penalty_counts[worst_s[0]] += 1
            else:
                self.penalty_counts["equal"] += 1

        # --- SLA violations (per slice) ---
        for s in L:
            if s not in self.sla_violations:
                self.sla_violations[s] = 0
            if L[s] > L_max[s]:
                self.sla_violations[s] += 1

        # --- Shield intervention ---
        if shield_info.get("intervened", False):
            self.shield_interventions += 1

        # --- QP infeasibility ---
        if shield_info.get("infeasible", False):
            self.qp_infeasibilities += 1

        # --- Accumulate service ---
        for s in mu:
            if s not in self.total_service:
                self.total_service[s] = 0.0
            self.total_service[s] += mu[s]

        # --- Store per-step data ---
        for s in L:
            if s not in self.latencies:
                self.latencies[s] = []
            self.latencies[s].append(L[s])
        for s in b:
            if s not in self.allocations:
                self.allocations[s] = []
            self.allocations[s].append(b[s])

    def summary(self) -> dict:
        """Compute aggregate summary statistics for the episode.

        Returns
        -------
        dict
            Keys:
            - budget_viol_rate: fraction of windows with sum(b) > B
            - sla_viol_rate_vr: fraction of windows VR exceeded L_max
            - sla_viol_rate_embb: fraction of windows eMBB exceeded L_max
            - sla_viol_rate_avg: mean of per-slice SLA violation rates
            - total_service_vr: cumulative service delivered by VR slice
            - total_service_embb: cumulative service delivered by eMBB slice
            - total_service: sum across both slices
            - mean_latency_vr: mean latency for VR slice
            - mean_latency_embb: mean latency for eMBB slice
            - shield_intervention_rate: fraction of windows shield intervened
            - qp_infeasibility_rate: fraction of windows QP was infeasible
            - embb_penalty_fraction: fraction of violations where eMBB suffered more
            - vr_penalty_fraction: fraction of violations where VR suffered more
        """
        if self.T == 0:
            raise ValueError("No steps recorded; cannot compute summary.")

        slices = list(self.sla_violations.keys())
        sla_rates = {
            s: self.sla_violations[s] / self.T for s in slices
        }
        mean_lats = {
            s: (sum(self.latencies[s]) / len(self.latencies[s])
                if self.latencies[s] else 0.0)
            for s in slices
        }
        
        # Dynamic penalty counts/fractions will be added to `out`
        pass

        out = {
            "budget_viol_rate": self.budget_violations / self.T,
            "sla_viol_rate_avg": sum(sla_rates.values()) / len(sla_rates),
            "total_service": sum(self.total_service.values()),
            "shield_intervention_rate": self.shield_interventions / self.T,
            "qp_infeasibility_rate": self.qp_infeasibilities / self.T,
            "mean_delta_l_steps": self.delta_l_sum / self.T,
            "mean_delta_l_viol_steps": (self.delta_l_viol_sum / self.budget_violations
                                        if self.budget_violations > 0 else 0.0),
            "resource_utilization": self.exec_sum / (self.T * self.B),
            "resource_wastage": 1.0 - self.exec_sum / (self.T * self.B),
        }
        
        # Export raw counts and fractions dynamically
        for k, v in self.penalty_counts.items():
            out[f"penalty_count_{k}"] = v
            out[f"penalty_fraction_{k}"] = (v / self.budget_violations) if self.budget_violations > 0 else 0.0

        # Legacy compatibility fallback for old scripts
        if "vr" in self.penalty_counts and "embb" in self.penalty_counts:
            out["vr_penalty_fraction"] = out.get("penalty_fraction_vr", 0.0)
            out["embb_penalty_fraction"] = out.get("penalty_fraction_embb", 0.0)
            
        for s in slices:
            out[f"sla_viol_rate_{s}"] = sla_rates.get(s, 0.0)
            out[f"total_service_{s}"] = self.total_service.get(s, 0.0)
            out[f"mean_latency_{s}"] = mean_lats.get(s, 0.0)
        return out
