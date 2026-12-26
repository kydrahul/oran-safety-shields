"""Window-by-window replay of the paper simulator for the interactive demo.

Each call to ``Episode.step`` advances one 10 ms decision window and returns a
complete snapshot: arrivals, queues, proposals, caps, MAC scaling, executed
grants, latency, and which slice paid the larger incremental penalty.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from config import SimConfig, get_default_config
from demand import (
    make_arrival_sequence,
    make_mmpp_arrival_sequence,
    make_pareto_arrival_sequence,
)
from dynamics import latency, service_rate, step_queue
from policy import (
    compute_delay_aware_caps,
    compute_margin_caps,
    compute_peak_hold_caps,
    compute_per_agent_caps,
    compute_symmetric_caps,
    compute_uptrend_caps,
    greedy_manager,
)
from projection import project_dict
from shields import no_shield


DELTA_MS = 10.0


def _arrivals(cfg: SimConfig, rng: np.random.Generator, traffic: str) -> dict[str, np.ndarray]:
    if traffic == "pareto":
        return make_pareto_arrival_sequence(
            T=cfg.T, a_base=cfg.a_base, burst_prob=cfg.burst_prob,
            burst_amp=cfg.burst_amp, rho=cfg.rho, rng=rng,
        )
    if traffic == "mmpp":
        return make_mmpp_arrival_sequence(
            T=cfg.T, a_base=cfg.a_base, burst_amp=cfg.burst_amp, rho=cfg.rho, rng=rng,
        )
    return make_arrival_sequence(
        T=cfg.T, a_base=cfg.a_base, burst_prob=cfg.burst_prob,
        burst_amp=cfg.burst_amp, rho=cfg.rho, rng=rng,
    )


def _mac_scale(b: dict[str, float], B: float) -> tuple[dict[str, float], float, bool]:
    total = sum(b.values())
    if total <= B + 1e-9:
        return dict(b), 1.0, False
    f = B / total
    return {s: b[s] * f for s in b}, f, True


def _who_paid(L: dict[str, float], L_ideal: dict[str, float], violated: bool) -> str | None:
    if not violated:
        return None
    penalties = {s: L[s] - L_ideal[s] for s in L}
    max_p = max(penalties.values())
    worst = [s for s, p in penalties.items() if max_p - p <= 1e-4]
    if len(worst) == 1:
        return worst[0]
    return "equal"


@dataclass
class SliceState:
    t: int = 0
    queues: dict[str, float] = field(default_factory=dict)
    d_prev: dict[str, float] = field(default_factory=dict)
    d_prev2: dict[str, float] = field(default_factory=dict)
    d_prev3: dict[str, float] = field(default_factory=dict)
    viol: int = 0
    n: int = 0
    embb_worse: int = 0
    viol_events: int = 0


class Side:
    """One shielding condition driven by a shared arrival trace."""

    def __init__(self, cfg: SimConfig, condition: str, arrivals: dict[str, np.ndarray]):
        self.cfg = cfg
        self.condition = condition
        self.arrivals = arrivals
        self.slices = list(cfg.a_base.keys())
        self.state = SliceState(
            queues={s: 0.0 for s in self.slices},
            d_prev=dict(cfg.a_base),
            d_prev2=dict(cfg.a_base),
            d_prev3=dict(cfg.a_base),
        )
        self.history: list[dict[str, Any]] = []

    def snapshot_idle(self) -> dict[str, Any]:
        return {
            "t": -1,
            "condition": self.condition,
            "queues": dict(self.state.queues),
            "arrivals": {s: 0.0 for s in self.slices},
            "proposals": {s: 0.0 for s in self.slices},
            "caps": {s: None for s in self.slices},
            "grants": {s: 0.0 for s in self.slices},
            "latency_steps": {s: 0.0 for s in self.slices},
            "latency_ms": {s: 0.0 for s in self.slices},
            "proposed_sum": 0.0,
            "executed_sum": 0.0,
            "B": self.cfg.B,
            "f": 1.0,
            "violated": False,
            "who_paid": None,
            "done": False,
            "viol_rate": 0.0,
            "embb_worse_frac": 0.0,
        }

    def step(self) -> dict[str, Any]:
        cfg = self.cfg
        t = self.state.t
        if t >= cfg.T:
            snap = self.history[-1] if self.history else self.snapshot_idle()
            snap = dict(snap)
            snap["done"] = True
            return snap

        queues = self.state.queues
        B = cfg.B
        caps = {s: None for s in self.slices}

        if self.condition == "per_agent":
            caps = compute_per_agent_caps(self.state.d_prev, self.state.d_prev2, cfg.k, B)
            proposals = {}
            for s in self.slices:
                greedy = queues[s] / cfg.k[s] if cfg.k[s] > 0 else 0.0
                proposals[s] = max(0.0, min(greedy, caps[s]))
        elif self.condition == "symmetric_caps":
            caps = compute_symmetric_caps(self.state.d_prev, cfg.k, B)
            proposals = {}
            for s in self.slices:
                greedy = queues[s] / cfg.k[s] if cfg.k[s] > 0 else 0.0
                proposals[s] = max(0.0, min(greedy, caps[s]))
        elif self.condition == "delay_aware":
            caps = compute_delay_aware_caps(
                self.state.d_prev, self.state.d_prev2, self.state.d_prev3, cfg.k, B,
            )
            proposals = {}
            for s in self.slices:
                greedy = queues[s] / cfg.k[s] if cfg.k[s] > 0 else 0.0
                proposals[s] = max(0.0, min(greedy, caps[s]))
        elif self.condition == "margin_caps":
            caps = compute_margin_caps(
                self.state.d_prev, self.state.d_prev2, cfg.k, B, cfg.burst_amp,
            )
            proposals = {}
            for s in self.slices:
                greedy = queues[s] / cfg.k[s] if cfg.k[s] > 0 else 0.0
                proposals[s] = max(0.0, min(greedy, caps[s]))
        elif self.condition == "mild_margin":
            caps = compute_margin_caps(
                self.state.d_prev, self.state.d_prev2, cfg.k, B,
                cfg.burst_prob * cfg.burst_amp,
            )
            proposals = {}
            for s in self.slices:
                greedy = queues[s] / cfg.k[s] if cfg.k[s] > 0 else 0.0
                proposals[s] = max(0.0, min(greedy, caps[s]))
        elif self.condition == "peak_hold":
            caps = compute_peak_hold_caps(
                self.state.d_prev, self.state.d_prev2, self.state.d_prev3, cfg.k, B,
            )
            proposals = {}
            for s in self.slices:
                greedy = queues[s] / cfg.k[s] if cfg.k[s] > 0 else 0.0
                proposals[s] = max(0.0, min(greedy, caps[s]))
        elif self.condition == "uptrend":
            caps = compute_uptrend_caps(
                self.state.d_prev, self.state.d_prev2, self.state.d_prev3, cfg.k, B,
            )
            proposals = {}
            for s in self.slices:
                greedy = queues[s] / cfg.k[s] if cfg.k[s] > 0 else 0.0
                proposals[s] = max(0.0, min(greedy, caps[s]))
        elif self.condition == "factored_repair":
            caps = compute_per_agent_caps(self.state.d_prev, self.state.d_prev2, cfg.k, B)
            proposals = {}
            for s in self.slices:
                greedy = queues[s] / cfg.k[s] if cfg.k[s] > 0 else 0.0
                proposals[s] = max(0.0, min(greedy, caps[s]))
            if sum(proposals.values()) > B + 1e-9:
                proposals, _ = project_dict(proposals, B, cfg.b_max)
        elif self.condition == "joint_qp":
            proposals = {
                s: queues[s] / cfg.k[s] if cfg.k[s] > 0 else 0.0 for s in self.slices
            }
            proposals, _ = project_dict(proposals, B, cfg.b_max)
        elif self.condition == "unshielded":
            proposals = {
                s: queues[s] / cfg.k[s] if cfg.k[s] > 0 else 0.0 for s in self.slices
            }
            proposals, _ = no_shield(proposals)
        elif self.condition == "greedy_shield":
            raw = greedy_manager(self.slices, B)
            caps = compute_per_agent_caps(self.state.d_prev, self.state.d_prev2, cfg.k, B)
            proposals = {s: max(0.0, min(raw[s], caps[s])) for s in self.slices}
        else:
            raise ValueError(f"Unknown condition: {self.condition}")

        mu_ideal = {s: service_rate(proposals[s], cfg.k[s]) for s in self.slices}
        L_ideal = {s: latency(queues[s], mu_ideal[s]) for s in self.slices}
        grants, f, violated = _mac_scale(proposals, B)
        mu = {s: service_rate(grants[s], cfg.k[s]) for s in self.slices}
        L = {s: latency(queues[s], mu[s]) for s in self.slices}
        who = _who_paid(L, L_ideal, violated)

        arrivals_t = {s: float(self.arrivals[s][t]) for s in self.slices}
        next_queues = {
            s: step_queue(queues[s], arrivals_t[s], mu[s], cfg.q_max) for s in self.slices
        }

        self.state.n += 1
        if violated:
            self.state.viol += 1
            self.state.viol_events += 1
            if who == "embb":
                self.state.embb_worse += 1

        snap = {
            "t": t,
            "condition": self.condition,
            "queues": {s: float(queues[s]) for s in self.slices},
            "queues_next": {s: float(next_queues[s]) for s in self.slices},
            "arrivals": arrivals_t,
            "proposals": {s: float(proposals[s]) for s in self.slices},
            "caps": {s: (None if caps[s] is None else float(caps[s])) for s in self.slices},
            "grants": {s: float(grants[s]) for s in self.slices},
            "latency_steps": {s: float(L[s]) for s in self.slices},
            "latency_ms": {s: float(L[s] * DELTA_MS) for s in self.slices},
            "latency_ideal_ms": {s: float(L_ideal[s] * DELTA_MS) for s in self.slices},
            "proposed_sum": float(sum(proposals.values())),
            "executed_sum": float(sum(grants.values())),
            "B": float(B),
            "f": float(f),
            "violated": bool(violated),
            "who_paid": who,
            "done": t + 1 >= cfg.T,
            "viol_rate": self.state.viol / self.state.n,
            "embb_worse_frac": (
                self.state.embb_worse / self.state.viol_events if self.state.viol_events else 0.0
            ),
            "d_own": {s: float(self.state.d_prev[s]) for s in self.slices},
            "d_cross": {s: float(self.state.d_prev2[s]) for s in self.slices},
        }

        self.state.queues = next_queues
        self.state.d_prev3 = dict(self.state.d_prev2)
        self.state.d_prev2 = dict(self.state.d_prev)
        self.state.d_prev = dict(arrivals_t)
        self.state.t = t + 1
        self.history.append(snap)
        return snap


class Episode:
    """Paired replay: left and right conditions share the same arrivals."""

    def __init__(
        self,
        *,
        seed: int = 0,
        rho: float = 0.8,
        kappa: float = 1.5,
        B: float = 10.0,
        T: int = 200,
        traffic: str = "bernoulli",
        left: str = "per_agent",
        right: str = "joint_qp",
    ):
        cfg = get_default_config()
        k_embb = 1.0
        k_vr = float(kappa) * k_embb
        cfg = replace(
            cfg,
            rho=float(rho),
            B=float(B),
            T=int(T),
            k={"vr": k_vr, "embb": k_embb},
            b_max={"vr": float(B), "embb": float(B)},
            q_max=100.0 * (float(B) / 10.0),
        )
        rng = np.random.default_rng(int(seed))
        arrivals = _arrivals(cfg, rng, traffic)
        self.cfg = cfg
        self.seed = int(seed)
        self.traffic = traffic
        self.arrivals = arrivals
        self.left = Side(cfg, left, arrivals)
        self.right = Side(cfg, right, arrivals)
        self.t = 0
        self.left_hist: list[dict[str, Any]] = []
        self.right_hist: list[dict[str, Any]] = []

    def current(self) -> dict[str, Any]:
        if not self.left_hist:
            return self.pack(self.left.snapshot_idle(), self.right.snapshot_idle())
        return self.pack(self.left_hist[-1], self.right_hist[-1])

    def pack(self, left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "rho": self.cfg.rho,
            "kappa": self.cfg.k["vr"] / self.cfg.k["embb"],
            "B": self.cfg.B,
            "T": self.cfg.T,
            "traffic": self.traffic,
            "t": left["t"],
            "done": bool(left.get("done") and right.get("done")),
            "left": left,
            "right": right,
            "left_series": self._series(self.left_hist),
            "right_series": self._series(self.right_hist),
        }

    def _series(self, hist: list[dict[str, Any]]) -> dict[str, list]:
        return {
            "t": [h["t"] for h in hist],
            "proposed_sum": [h["proposed_sum"] for h in hist],
            "q_vr": [h["queues"]["vr"] for h in hist],
            "q_embb": [h["queues"]["embb"] for h in hist],
            "L_vr": [h["latency_ms"]["vr"] for h in hist],
            "L_embb": [h["latency_ms"]["embb"] for h in hist],
            "violated": [h["violated"] for h in hist],
        }

    def step(self) -> dict[str, Any]:
        if self.t >= self.cfg.T:
            return self.current()
        left = self.left.step()
        right = self.right.step()
        self.left_hist.append(left)
        self.right_hist.append(right)
        self.t += 1
        return self.pack(left, right)

    def jump_to_violation(self) -> dict[str, Any]:
        """Advance until the left (usually factored) side violates, or the episode ends."""
        if self.t >= self.cfg.T:
            return self.current()
        # If the current window is already a violation, move forward first.
        if self.left_hist and self.left_hist[-1]["violated"]:
            self.step()
        while self.t < self.cfg.T:
            snap = self.step()
            if snap["left"]["violated"] or snap["right"]["violated"]:
                return snap
        return self.current()

    def run_all(self) -> dict[str, Any]:
        while self.t < self.cfg.T:
            self.step()
        return self.current()


def find_demo_seed(max_seed: int = 40) -> int:
    """Pick a seed whose factored run has a correlated-burst violation with eMBB worse."""
    for seed in range(max_seed):
        ep = Episode(seed=seed, rho=0.8, kappa=1.5, left="per_agent", right="joint_qp")
        while ep.t < ep.cfg.T:
            snap = ep.step()
            left = snap["left"]
            burst = left["arrivals"]["vr"] > 8.0 and left["arrivals"]["embb"] > 7.0
            if left["violated"] and left["who_paid"] == "embb" and burst and left["t"] > 5:
                return seed
    return 0
