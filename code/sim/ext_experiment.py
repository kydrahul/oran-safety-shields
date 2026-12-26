"""Extended experiment loop: variable lag, traces, integer PRBs, tail metrics.

The paper conditions stay available. New knobs do not change the default
headline path used by sim.reproduce.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from config import SimConfig, get_default_config
from demand import make_arrival_sequence, make_mmpp_arrival_sequence, make_pareto_arrival_sequence
from dynamics import latency, service_rate, step_queue
from metrics import RunMetrics
from metrics_ext import SLA_STEPS, episode_tail_metrics
from policy import (
    compute_delay_aware_caps,
    compute_margin_caps,
    compute_peak_hold_caps,
    compute_per_agent_caps,
    compute_symmetric_caps,
    compute_uptrend_caps,
)
from projection import project_dict
from shields import no_shield


def _arrivals(cfg, rng, traffic, external=None):
    if external is not None:
        return {s: np.asarray(external[s][: cfg.T], dtype=float) for s in cfg.a_base}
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


def _history_value(hist, lag, fallback):
    idx = len(hist) - lag
    if idx < 0:
        return fallback
    return hist[idx]


def compute_lagged_caps(demand_hist, slices, k, B, own_lag, cross_lag_for):
    """Factored caps with configurable own/cross lags.

    cross_lag_for(s) returns the lag used by slice s for every other slice.
    """
    caps = {}
    for s in slices:
        own = _history_value(demand_hist[s], own_lag, 0.0) / k[s] if k[s] > 0 else 0.0
        cross = 0.0
        lag_c = cross_lag_for(s)
        for o in slices:
            if o == s:
                continue
            d = _history_value(demand_hist[o], lag_c, 0.0)
            cross += d / k[o] if k[o] > 0 else 0.0
        denom = own + cross
        caps[s] = (B / len(slices)) if denom <= 0 else B * own / denom
    return caps


def _integerise(b, B):
    """Round grants to integer PRBs and repair the sum back to at most B."""
    slices = list(b.keys())
    raw = np.array([max(0.0, b[s]) for s in slices], dtype=float)
    ints = np.floor(raw + 1e-9)
    # Distribute leftover PRBs by largest remainder, without exceeding B.
    remain = int(min(B, np.floor(B + 1e-9))) - int(ints.sum())
    if remain > 0:
        order = np.argsort(-(raw - ints))
        for i in order:
            if remain <= 0:
                break
            if ints[i] < B:
                ints[i] += 1
                remain -= 1
    while ints.sum() > B + 1e-9:
        j = int(np.argmax(ints))
        ints[j] -= 1
    return {s: float(ints[i]) for i, s in enumerate(slices)}


def run_ext_episode(
    cfg: SimConfig,
    condition: str,
    rng: np.random.Generator,
    *,
    traffic: str = "bernoulli",
    lag_mode: str = "paper",
    integer_prb: bool = False,
    external_arrivals=None,
    sla_steps=None,
    load_scale: float = 1.0,
):
    slices = list(cfg.a_base.keys())
    arrivals = _arrivals(cfg, rng, traffic, external_arrivals)
    if load_scale != 1.0:
        arrivals = {s: arrivals[s] * load_scale for s in slices}

    queues = {s: 0.0 for s in slices}
    demand_hist = {s: [] for s in slices}
    d_prev = dict(cfg.a_base)
    d_prev2 = dict(cfg.a_base)
    d_prev3 = dict(cfg.a_base)
    metrics = RunMetrics(slice_keys=slices, B=cfg.B)
    lat_series = {s: [] for s in slices}
    exec_sum = 0.0
    repair_count = 0

    # Two-state delay: most windows lag-2, occasional lag-3 bursts of staleness.
    delay_state = 2

    for t in range(cfg.T):
        if lag_mode == "symmetric":
            caps = compute_symmetric_caps(d_prev, cfg.k, cfg.B)
        elif lag_mode == "paper":
            caps = compute_per_agent_caps(d_prev, d_prev2, cfg.k, cfg.B)
        elif lag_mode == "uniform123":
            # Draw one cross lag per slice per window from {1,2,3}.
            drawn = {s: int(rng.integers(1, 4)) for s in slices}
            caps = compute_lagged_caps(
                demand_hist, slices, cfg.k, cfg.B, own_lag=1,
                cross_lag_for=lambda s, drawn=drawn: drawn[s],
            )
        elif lag_mode == "twostate":
            if delay_state == 2:
                delay_state = 3 if rng.random() < 0.20 else 2
            else:
                delay_state = 2 if rng.random() < 0.45 else 3
            caps = compute_lagged_caps(
                demand_hist, slices, cfg.k, cfg.B, own_lag=1,
                cross_lag_for=lambda s, delay_state=delay_state: delay_state,
            )
        else:
            raise ValueError(lag_mode)

        local_caps = {
            "per_agent", "delay_aware", "margin_caps", "mild_margin",
            "peak_hold", "uptrend", "factored_repair",
        }
        if condition in local_caps:
            if condition == "delay_aware":
                caps = compute_delay_aware_caps(d_prev, d_prev2, d_prev3, cfg.k, cfg.B)
            elif condition == "margin_caps":
                caps = compute_margin_caps(d_prev, d_prev2, cfg.k, cfg.B, cfg.burst_amp)
            elif condition == "mild_margin":
                caps = compute_margin_caps(
                    d_prev, d_prev2, cfg.k, cfg.B, cfg.burst_prob * cfg.burst_amp,
                )
            elif condition == "peak_hold":
                caps = compute_peak_hold_caps(d_prev, d_prev2, d_prev3, cfg.k, cfg.B)
            elif condition == "uptrend":
                caps = compute_uptrend_caps(d_prev, d_prev2, d_prev3, cfg.k, cfg.B)
            b = {}
            for s in slices:
                greedy = queues[s] / cfg.k[s] if cfg.k[s] > 0 else 0.0
                b[s] = max(0.0, min(greedy, caps[s]))
            info = {"intervened": True}
            if condition == "factored_repair" and sum(b.values()) > cfg.B + 1e-9:
                b, info = project_dict(b, cfg.B, cfg.b_max)
                repair_count += 1
        elif condition == "joint_qp":
            prop = {s: queues[s] / cfg.k[s] if cfg.k[s] > 0 else 0.0 for s in slices}
            b, info = project_dict(prop, cfg.B, cfg.b_max)
        elif condition == "unshielded":
            prop = {s: queues[s] / cfg.k[s] if cfg.k[s] > 0 else 0.0 for s in slices}
            b, info = no_shield(prop)
        else:
            raise ValueError(condition)

        if integer_prb:
            # Shields still propose continuous values; MAC grants integer PRBs.
            # Violations are counted on the pre-MAC shield output, matching the paper.
            pass

        mu_ideal = {s: service_rate(b[s], cfg.k[s]) for s in slices}
        L_ideal = {s: latency(queues[s], mu_ideal[s]) for s in slices}

        b_sum = sum(b.values())
        if b_sum <= cfg.B + 1e-9:
            b_exec = dict(b)
        else:
            b_exec = {s: b[s] * (cfg.B / b_sum) for s in slices}

        if integer_prb:
            b_exec = _integerise(b_exec, cfg.B)

        exec_sum += sum(b_exec.values())
        mu = {s: service_rate(b_exec[s], cfg.k[s]) for s in slices}
        L = {s: latency(queues[s], mu[s]) for s in slices}
        metrics.record_step(
            t=t, b=b, q=queues, L=L, mu=mu, L_max=cfg.L_max, B=cfg.B,
            shield_info=info, L_ideal=L_ideal,
        )
        for s in slices:
            lat_series[s].append(L[s])
            queues[s] = step_queue(queues[s], float(arrivals[s][t]), mu[s], cfg.q_max)
            demand_hist[s].append(float(arrivals[s][t]))
        d_prev3 = dict(d_prev2)
        d_prev2 = dict(d_prev)
        d_prev = {s: float(arrivals[s][t]) for s in slices}

    summary = metrics.summary()
    summary.update(episode_tail_metrics(lat_series, sla_steps or SLA_STEPS))
    summary["resource_utilization"] = exec_sum / (cfg.T * cfg.B)
    summary["repair_rate"] = repair_count / cfg.T
    return summary


def run_ext_grid(cfg, conditions, n_seeds, **kwargs) -> pd.DataFrame:
    rows = []
    for cond in conditions:
        for seed in range(n_seeds):
            rng = np.random.default_rng(seed)
            summary = run_ext_episode(cfg, cond, rng, **kwargs)
            rows.append({"condition": cond, "seed": seed, **summary})
    return pd.DataFrame(rows)
