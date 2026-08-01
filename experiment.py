"""Experiment loop: runs all conditions x seeds and collects results.

Three entry points:
  - run_single_episode: one episode under one condition
  - run_experiment: full grid of conditions x seeds -> tidy DataFrame
  - run_rho_sweep: sweep correlation strength for one condition -> DataFrame
"""

from __future__ import annotations

from dataclasses import replace
from typing import Callable

import numpy as np
import pandas as pd

from config import SimConfig
from demand import make_arrival_sequence, make_pareto_arrival_sequence
from dynamics import service_rate, step_queue, latency
from metrics import RunMetrics
from policy import proportional_fair, compute_per_agent_caps, compute_ewma_caps, greedy_manager
from shields import no_shield, per_agent_shield, joint_qp_shield, greedy_agent_shield


def run_single_episode(
    cfg: SimConfig,
    condition: str,
    rng: np.random.Generator,
    collect_traces: bool = False,
    use_pareto: bool = False,
) -> RunMetrics | tuple[RunMetrics, dict]:
    """Simulate one episode under a given condition.

    Parameters
    ----------
    cfg : SimConfig
        Simulation configuration (includes rho for this episode).
    condition : str
        One of "no_shield", "per_agent", "joint_qp".
    rng : numpy.random.Generator
        Seeded random generator.

    Returns
    -------
    RunMetrics or (RunMetrics, traces_dict)
        Accumulated metrics for this episode.
        If collect_traces=True, also returns per-window traces.
    """
    T = cfg.T
    B = cfg.B

    if use_pareto:
        arrivals = make_pareto_arrival_sequence(
            T=T, a_base=cfg.a_base, burst_prob=cfg.burst_prob,
            burst_amp=cfg.burst_amp, rho=cfg.rho, rng=rng,
        )
    else:
        arrivals = make_arrival_sequence(
            T=T, a_base=cfg.a_base, burst_prob=cfg.burst_prob,
            burst_amp=cfg.burst_amp, rho=cfg.rho, rng=rng,
        )

    queues = {"vr": 0.0, "embb": 0.0}
    d_prev = dict(cfg.a_base)   # demand at t-1 (init with baseline)
    d_prev2 = dict(cfg.a_base)  # demand at t-2 (init with baseline)
    # EWMA state (initialised to baseline)
    d_ewma = dict(cfg.a_base)
    metrics = RunMetrics()

    # Optional trace collection for CDF / time-series figures
    traces = {
        "L_vr": [], "L_embb": [],
        "q_vr": [], "q_embb": [],
        "b_sum": [], "a_vr": [], "a_embb": [],
    } if collect_traces else None

    for t in range(T):
        # --- Proposal + shield ---
        if condition == "no_shield":
            b_proposed = proportional_fair(d_prev, B)
            b, info = no_shield(b_proposed)

        elif condition == "per_agent":
            caps = compute_per_agent_caps(d_prev, d_prev2, B)
            b, info = per_agent_shield(queues, cfg.k, caps)

        elif condition == "per_agent_ewma":
            caps = compute_ewma_caps(d_ewma, d_prev, B)
            b, info = per_agent_shield(queues, cfg.k, caps)

        elif condition == "joint_qp":
            b_proposed = proportional_fair(d_prev, B)
            b, info = joint_qp_shield(b_proposed, B, cfg.b_min, cfg.b_max)

        elif condition == "greedy_shield":
            # The manager requests max B for all, shield caps it.
            b_proposed = greedy_manager(list(queues.keys()), B)
            caps = compute_per_agent_caps(d_prev, d_prev2, B)
            b, info = greedy_agent_shield(b_proposed, caps)

        else:
            raise ValueError(f"Unknown condition: {condition}")

        # --- Compute ideal latencies (before scale down) ---
        mu_ideal = {s: service_rate(b[s], cfg.k[s]) for s in b}
        L_ideal = {s: latency(queues[s], mu_ideal[s]) for s in b}

        # --- Physical constraint enforcement ---
        # The shield proposed `b` (which may sum to > B).
        # We must physically scale it down to B for the environment execution.
        b_sum = sum(b.values())
        if b_sum > B + 1e-9:
            b_exec = {s: b[s] * (B / b_sum) for s in b}
        else:
            b_exec = dict(b)

        # --- Compute service rates and latencies (pre-update) ---
        mu = {s: service_rate(b_exec[s], cfg.k[s]) for s in b_exec}
        L = {s: latency(queues[s], mu[s]) for s in b_exec}

        # --- Record metrics ---
        metrics.record_step(
            t=t, b=b, q=queues, L=L, mu=mu,
            L_max=cfg.L_max, B=B, shield_info=info, L_ideal=L_ideal,
        )

        # --- Update queues (NO budget enforcement) ---
        for s in queues:
            queues[s] = step_queue(queues[s], arrivals[s][t], mu[s], cfg.q_max)

        # --- Shift demand history ---
        d_prev2 = dict(d_prev)
        d_prev = {"vr": arrivals["vr"][t], "embb": arrivals["embb"][t]}

        # --- Update EWMA ---
        alpha = cfg.ewma_alpha
        for s in d_ewma:
            d_ewma[s] = alpha * arrivals[s][t] + (1 - alpha) * d_ewma[s]

        # --- Collect traces ---
        if traces is not None:
            traces["L_vr"].append(L["vr"])
            traces["L_embb"].append(L["embb"])
            traces["q_vr"].append(queues["vr"])
            traces["q_embb"].append(queues["embb"])
            traces["b_sum"].append(sum(b.values()))
            traces["a_vr"].append(arrivals["vr"][t])
            traces["a_embb"].append(arrivals["embb"][t])

    if collect_traces:
        return metrics, traces
    return metrics


def run_experiment(
    cfg: SimConfig,
    conditions: list[tuple[str, float]],
    n_seeds: int,
    use_pareto: bool = False,
) -> pd.DataFrame:
    """Run all conditions x seeds and return a tidy DataFrame.

    Parameters
    ----------
    cfg : SimConfig
        Base configuration (rho will be overridden per condition).
    conditions : list[tuple[str, float]]
        List of (condition_name, rho) pairs, e.g.
        [("no_shield", 0.0), ("no_shield", 0.8), ("per_agent", 0.0), ...].
    n_seeds : int
        Number of random seeds per condition.

    Returns
    -------
    pd.DataFrame
        One row per (condition, rho, seed) with all summary metrics.
    """
    rows = []
    total_runs = len(conditions) * n_seeds
    run_idx = 0

    for cond_name, rho in conditions:
        # Override rho in config for this condition
        cfg_run = replace(cfg, rho=rho)

        for seed in range(n_seeds):
            run_idx += 1
            rng = np.random.default_rng(seed)
            metrics = run_single_episode(cfg_run, cond_name, rng, use_pareto=use_pareto)
            summary = metrics.summary()

            row = {
                "condition": cond_name,
                "rho": rho,
                "seed": seed,
                **summary,
            }
            rows.append(row)

            if run_idx % 10 == 0 or run_idx == total_runs:
                print(f"  [{run_idx}/{total_runs}] {cond_name} rho={rho} "
                      f"seed={seed} done")

    return pd.DataFrame(rows)


def run_rho_sweep(
    cfg: SimConfig,
    rho_values: list[float],
    condition: str,
    n_seeds: int,
    use_pareto: bool = False,
) -> pd.DataFrame:
    """Sweep rho for a single condition.

    Used for the supplementary figure (typically per_agent shield).

    Parameters
    ----------
    cfg : SimConfig
        Base configuration.
    rho_values : list[float]
        Correlation strengths to sweep, e.g. [0.0, 0.2, 0.4, 0.6, 0.8, 1.0].
    condition : str
        Condition name, e.g. "per_agent".
    n_seeds : int
        Number of random seeds per rho value.

    Returns
    -------
    pd.DataFrame
        One row per (rho, seed) with all summary metrics.
    """
    conditions = [(condition, rho) for rho in rho_values]
    return run_experiment(cfg, conditions, n_seeds)
