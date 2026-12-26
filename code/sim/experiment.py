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
from demand import make_arrival_sequence, make_pareto_arrival_sequence, make_mmpp_arrival_sequence
from dynamics import service_rate, step_queue, latency
from metrics import RunMetrics
from policy import proportional_fair, compute_per_agent_caps, compute_symmetric_caps, compute_ewma_caps, compute_consensus_caps, greedy_manager
from shields import no_shield, per_agent_shield, joint_qp_shield, greedy_agent_shield, primal_dual_shield, consensus_shield


def run_single_episode(
    cfg: SimConfig,
    condition: str,
    rng: np.random.Generator,
    collect_traces: bool = False,
    use_pareto: bool = False,
    use_mmpp: bool = False,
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

    if use_mmpp:
        arrivals = make_mmpp_arrival_sequence(
            T=T, a_base=cfg.a_base, burst_amp=cfg.burst_amp, rho=cfg.rho, rng=rng,
        )
    elif use_pareto:
        arrivals = make_pareto_arrival_sequence(
            T=T, a_base=cfg.a_base, burst_prob=cfg.burst_prob,
            burst_amp=cfg.burst_amp, rho=cfg.rho, rng=rng,
        )
    else:
        arrivals = make_arrival_sequence(
            T=T, a_base=cfg.a_base, burst_prob=cfg.burst_prob,
            burst_amp=cfg.burst_amp, rho=cfg.rho, rng=rng,
        )

    slices = list(cfg.a_base.keys())
    queues = {s: 0.0 for s in slices}
    d_prev = dict(cfg.a_base)   # demand at t-1 (init with baseline)
    d_prev2 = dict(cfg.a_base)  # demand at t-2 (init with baseline)
    # EWMA state (initialised to baseline)
    d_ewma = dict(cfg.a_base)
    d_ewma_prev = dict(cfg.a_base)
    metrics = RunMetrics(slice_keys=slices, B=B)

    # Optional trace collection for CDF / time-series figures
    if collect_traces:
        traces = {"b_sum": []}
        for s in slices:
            traces[f"L_{s}"] = []
            traces[f"q_{s}"] = []
            traces[f"a_{s}"] = []
    else:
        traces = None

    for t in range(T):
        # --- Proposal + shield ---
        if condition == "no_shield":
            b_proposed = proportional_fair(d_prev, cfg.k, B)
            b, info = no_shield(b_proposed)

        elif condition == "per_agent":
            caps = compute_per_agent_caps(d_prev, d_prev2, cfg.k, B)
            b, info = per_agent_shield(queues, cfg.k, caps)

        elif condition == "symmetric_caps":
            # Ablation: same-lag (symmetric) demand for own and cross estimates.
            caps = compute_symmetric_caps(d_prev, cfg.k, B)
            b, info = per_agent_shield(queues, cfg.k, caps)

        elif condition == "per_agent_ewma":
            caps = compute_ewma_caps(d_ewma, d_prev, cfg.k, B)
            b, info = per_agent_shield(queues, cfg.k, caps)

        elif condition == "joint_qp":
            # FAIR COMPARISON: give the QP the SAME unsafe greedy proposals
            # used by the factored shield (q_s/k_s, uncapped).
            b_proposed = {s: queues[s] / cfg.k[s] if cfg.k[s] > 0 else 0.0
                          for s in queues}
            b, info = joint_qp_shield(b_proposed, B, cfg.b_min, cfg.b_max)

        elif condition == "unshielded":
            # Pass-through baseline on the same unsafe greedy proposals.
            b_proposed = {s: queues[s] / cfg.k[s] if cfg.k[s] > 0 else 0.0
                          for s in queues}
            b, info = no_shield(b_proposed)

        elif condition == "primal_dual":
            b_proposed = proportional_fair(d_prev, cfg.k, B)
            b, info = primal_dual_shield(b_proposed, B, cfg.b_min, cfg.b_max)

        elif condition == "greedy_shield":
            # The manager requests max B for all, shield caps it.
            b_proposed = greedy_manager(list(queues.keys()), B)
            caps = compute_per_agent_caps(d_prev, d_prev2, cfg.k, B)
            b, info = greedy_agent_shield(b_proposed, caps)

        elif condition == "consensus":
            caps = compute_consensus_caps(d_ewma_prev, cfg.k, B)
            b, info = consensus_shield(queues, cfg.k, caps)

        else:
            raise ValueError(f"Unknown condition: {condition}")

        # --- Compute ideal latencies (before scale down) ---
        mu_ideal = {s: service_rate(b[s], cfg.k[s]) for s in b}
        L_ideal = {s: latency(queues[s], mu_ideal[s]) for s in b}

        # --- Physical constraint enforcement ---
        # The shield proposed `b` (which may sum to > B).
        # We must physically scale it down to B for the environment execution.
        b_sum = sum(b.values())
        if b_sum <= B + 1e-9:
            b_exec = dict(b)
        else:
            if cfg.mac_scheduler == "proportional":
                b_exec = {s: b[s] * (B / b_sum) for s in b}
            elif cfg.mac_scheduler == "weighted_pf":
                weighted_sum = sum(cfg.mac_weights.get(s, 1.0) * b[s] for s in b)
                if weighted_sum > 1e-9:
                    b_exec = {s: b[s] * cfg.mac_weights.get(s, 1.0) * (B / weighted_sum) for s in b}
                else:
                    b_exec = {s: 0.0 for s in b}
            elif cfg.mac_scheduler == "priority":
                b_exec = {}
                remaining_B = B
                for s in cfg.priority_order:
                    if s in b:
                        alloc = min(b[s], remaining_B)
                        b_exec[s] = alloc
                        remaining_B -= alloc
                for s in b:
                    if s not in b_exec:
                        b_exec[s] = 0.0
            elif cfg.mac_scheduler == "max_min":
                b_exec = {s: 0.0 for s in b}
                remaining_B = B
                unfulfilled = set(b.keys())
                while unfulfilled and remaining_B > 1e-9:
                    fair_share = remaining_B / len(unfulfilled)
                    new_unfulfilled = set()
                    for s in list(unfulfilled):
                        if b[s] - b_exec[s] <= fair_share:
                            remaining_B -= (b[s] - b_exec[s])
                            b_exec[s] = b[s]
                        else:
                            b_exec[s] += fair_share
                            remaining_B -= fair_share
                            new_unfulfilled.add(s)
                    unfulfilled = new_unfulfilled
            else:
                raise ValueError(f"Unknown mac_scheduler: {cfg.mac_scheduler}")

        metrics.exec_sum += sum(b_exec.values())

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
        d_prev = {s: arrivals[s][t] for s in slices}

        # --- Update EWMA ---
        alpha = cfg.ewma_alpha
        d_ewma_prev = dict(d_ewma)
        for s in d_ewma:
            d_ewma[s] = alpha * arrivals[s][t] + (1 - alpha) * d_ewma[s]

        # --- Collect traces ---
        if traces is not None:
            traces["b_sum"].append(sum(b.values()))
            for s in slices:
                traces[f"L_{s}"].append(L[s])
                traces[f"q_{s}"].append(queues[s])
                traces[f"a_{s}"].append(arrivals[s][t])

    if collect_traces:
        return metrics, traces
    return metrics


def run_experiment(
    cfg: SimConfig,
    conditions: list[tuple[str, float]],
    n_seeds: int,
    use_pareto: bool = False,
    use_mmpp: bool = False,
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
            metrics = run_single_episode(
                cfg_run, cond_name, rng, use_pareto=use_pareto, use_mmpp=use_mmpp
            )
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
