"""Run the full experiment pipeline and generate all paper artifacts.

Usage:
    python run.py [--seeds N]
"""

import argparse
import os
from dataclasses import replace

import pandas as pd
from config import get_default_config
from experiment import run_experiment, run_rho_sweep
from plot import plot_main_figure, plot_supplementary_figure

def main():
    parser = argparse.ArgumentParser(description="O-RAN Shield Simulation")
    parser.add_argument("--seeds", type=int, default=100, help="Number of random seeds")
    args = parser.parse_args()

    cfg = get_default_config()
    os.makedirs("results", exist_ok=True)
    os.makedirs("figures", exist_ok=True)

    print("=" * 70)
    print(f"STARTING FULL RUN ({args.seeds} seeds)")
    print("=" * 70)

    # 1. Main Experiment (4 conditions x 2 traffic modes)
    print("\n-- 1. Main Experiment Grid --\n")
    conditions = [
        ("no_shield", 0.0),
        ("no_shield", 0.8),
        ("per_agent", 0.0),
        ("per_agent", 0.8),
        ("per_agent_ewma", 0.0),
        ("per_agent_ewma", 0.8),
        ("greedy_shield", 0.0),
        ("greedy_shield", 0.8),
        ("joint_qp", 0.0),
        ("joint_qp", 0.8),
        ("primal_dual", 0.0),
        ("primal_dual", 0.8),
        ("consensus", 0.0),
        ("consensus", 0.8),
    ]
    df_main = run_experiment(cfg, conditions, n_seeds=args.seeds)
    df_main.to_csv("results/main_experiment.csv", index=False)
    print("  Saved: results/main_experiment.csv")

    print("\n  Summary (Mean Across Seeds):")
    agg_main = df_main.groupby(["condition", "rho"]).agg({
        "budget_viol_rate": "mean",
        "mean_latency_vr": "mean",
        "mean_latency_embb": "mean",
        "embb_penalty_fraction": "mean",
    }).reset_index()
    print(agg_main.to_string(index=False))

    plot_main_figure(df_main, save_path="figures/main_grouped_bar.pdf")

    # 2. Rho Sweep (per_agent + per_agent_ewma)
    print("\n-- 2. Rho Sweep --\n")
    rho_values = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    
    df_sweep_pa = run_rho_sweep(cfg, rho_values, condition="per_agent", n_seeds=args.seeds)
    df_sweep_ew = run_rho_sweep(cfg, rho_values, condition="per_agent_ewma", n_seeds=args.seeds)
    df_sweep = pd.concat([df_sweep_pa, df_sweep_ew], ignore_index=True)
    df_sweep.to_csv("results/rho_sweep.csv", index=False)
    print("  Saved: results/rho_sweep.csv")

    plot_supplementary_figure(df_sweep, save_path="figures/rho_sweep.pdf")

    # 3. p_burst Sensitivity Sweep
    print("\n-- 3. p_burst Sensitivity Sweep --\n")
    p_burst_values = [0.05, 0.15, 0.3, 0.5]
    rows = []
    for p_burst in p_burst_values:
        cfg_pb = replace(cfg, burst_prob=p_burst)
        for cond in ["per_agent", "per_agent_ewma"]:
            cond_pairs = [(cond, 0.8)]
            df_pb = run_experiment(cfg_pb, cond_pairs, n_seeds=args.seeds)
            df_pb["p_burst"] = p_burst
            rows.append(df_pb)
    
    df_pburst = pd.concat(rows, ignore_index=True)
    df_pburst.to_csv("results/pburst_sweep.csv", index=False)
    print("  Saved: results/pburst_sweep.csv")

    print("\n  p_burst sweep summary:")
    agg_pb = df_pburst.groupby(["condition", "p_burst"]).agg({
        "budget_viol_rate": "mean",
        "mean_latency_embb": "mean",
    }).reset_index()
    print(agg_pb.to_string(index=False))

    print("\n" + "=" * 70)
    
    # 4. Pareto Trace Validation
    print("\n-- 4. Pareto Trace Validation --\n")
    pareto_conditions = [
        ("no_shield", 0.8),
        ("per_agent", 0.8),
        ("per_agent_ewma", 0.8),
        ("greedy_shield", 0.8),
        ("joint_qp", 0.8),
    ]
    df_pareto = run_experiment(cfg, pareto_conditions, n_seeds=args.seeds, use_pareto=True)
    df_pareto.to_csv("results/pareto_trace.csv", index=False)
    print("  Saved: results/pareto_trace.csv")

    print("\n  Pareto Trace Summary:")
    agg_pareto = df_pareto.groupby(["condition"]).agg({
        "budget_viol_rate": "mean",
        "mean_latency_vr": "mean",
        "mean_latency_embb": "mean",
    }).reset_index()
    print(agg_pareto.to_string(index=False))

    print("\n" + "=" * 70)
    
    # 5. MMPP Trace Validation (New Baseline)
    print("\n-- 5. MMPP Trace Validation --\n")
    mmpp_conditions = [
        ("no_shield", 0.8),
        ("per_agent", 0.8),
        ("per_agent_ewma", 0.8),
        ("greedy_shield", 0.8),
        ("joint_qp", 0.8),
        ("primal_dual", 0.8),
    ]
    df_mmpp = run_experiment(cfg, mmpp_conditions, n_seeds=args.seeds, use_mmpp=True)
    df_mmpp.to_csv("results/mmpp_trace.csv", index=False)
    print("  Saved: results/mmpp_trace.csv")

    print("\n  MMPP Trace Summary:")
    agg_mmpp = df_mmpp.groupby(["condition"]).agg({
        "budget_viol_rate": "mean",
        "mean_latency_vr": "mean",
        "mean_latency_embb": "mean",
    }).reset_index()
    print(agg_mmpp.to_string(index=False))

    print("\n" + "=" * 70)
    
    # 6. Alpha Sensitivity Sweep for Consensus
    print("\n-- 6. Alpha Sensitivity Sweep (Consensus) --\n")
    alpha_values = [0.1, 0.3, 0.5, 0.7]
    rows_a = []
    for alpha in alpha_values:
        cfg_alpha = replace(cfg, ewma_alpha=alpha)
        df_alpha = run_experiment(cfg_alpha, [("consensus", 0.8)], n_seeds=args.seeds)
        df_alpha["alpha"] = alpha
        rows_a.append(df_alpha)
    
    df_alpha_sweep = pd.concat(rows_a, ignore_index=True)
    df_alpha_sweep.to_csv("results/alpha_sweep.csv", index=False)
    print("  Saved: results/alpha_sweep.csv")
    print(df_alpha_sweep.groupby("alpha")["budget_viol_rate"].mean().reset_index().to_string(index=False))

    print("\n" + "=" * 70)
    print("FULL RUN COMPLETE")
    print("=" * 70)

if __name__ == "__main__":
    main()
