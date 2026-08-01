"""Replot all figures: regenerate from CSVs + collect traces for new figures."""

import numpy as np
import pandas as pd
from dataclasses import replace
from config import get_default_config
from experiment import run_single_episode
from plot import (
    plot_main_figure, plot_supplementary_figure,
    plot_latency_cdf, plot_time_series, plot_pburst_sensitivity,
)


def collect_traces_for_cdf(cfg, conditions, n_seeds=10):
    """Collect per-window latency traces for CDF figure."""
    traces = {}
    for cond in conditions:
        all_lats = []
        for seed in range(n_seeds):
            cfg_run = replace(cfg, rho=0.8)
            rng = np.random.default_rng(seed)
            _, tr = run_single_episode(cfg_run, cond, rng, collect_traces=True)
            all_lats.extend(tr["L_embb"])
        traces[cond] = all_lats
    return traces


def collect_trace_single(cfg, cond, seed=0):
    """Collect one representative trace for time-series figure."""
    cfg_run = replace(cfg, rho=0.8)
    rng = np.random.default_rng(seed)
    _, tr = run_single_episode(cfg_run, cond, rng, collect_traces=True)
    return tr


def main():
    cfg = get_default_config()

    # 1. Main grouped bar (from CSV)
    print("-- Regenerating main figure --")
    df_main = pd.read_csv("results/main_experiment.csv")
    plot_main_figure(df_main, save_path="figures/main_grouped_bar.pdf")

    # 2. Rho sweep (from CSV)
    print("-- Regenerating rho sweep --")
    df_sweep = pd.read_csv("results/rho_sweep.csv")
    plot_supplementary_figure(df_sweep, save_path="figures/rho_sweep.pdf")

    # 3. Latency CDF (needs traces — run 10 seeds per condition)
    print("-- Collecting traces for CDF (10 seeds x 4 conditions) --")
    cdf_traces = collect_traces_for_cdf(
        cfg, ["no_shield", "per_agent", "per_agent_ewma", "joint_qp"], n_seeds=10
    )
    plot_latency_cdf(cdf_traces, save_path="figures/latency_cdf.pdf")

    # 4. Time-series trace (one representative seed)
    print("-- Collecting time-series traces --")
    ts_traces = {}
    for cond in ["per_agent", "joint_qp"]:
        ts_traces[cond] = collect_trace_single(cfg, cond, seed=0)
    plot_time_series(ts_traces, B=cfg.B, save_path="figures/time_series.pdf")

    # 5. p_burst sensitivity (from CSV)
    print("-- Regenerating p_burst sensitivity --")
    try:
        df_pb = pd.read_csv("results/pburst_sweep.csv")
        plot_pburst_sensitivity(df_pb, save_path="figures/pburst_sensitivity.pdf")
    except FileNotFoundError:
        print("  Skipping: results/pburst_sweep.csv not found (run run.py first)")

    print("\n-- All figures regenerated --")


if __name__ == "__main__":
    main()
