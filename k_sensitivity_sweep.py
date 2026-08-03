"""
k-sensitivity sweep: tests whether the eMBB latency-asymmetry finding
depends specifically on k_vr=1.5, k_embb=1.0, or generalizes across
spectral-efficiency ratios.

Directly addresses reviewer concern W3: "headline 4.3x / 100% claim
depends on a single asymmetric configuration."

Run from the repo root (same directory as config.py, experiment.py, etc.)
"""
import argparse
import os
from dataclasses import replace

import pandas as pd

from config import get_default_config
from experiment import run_experiment


def main():
    parser = argparse.ArgumentParser(description="k-sensitivity sweep")
    parser.add_argument("--seeds", type=int, default=100,
                         help="Number of random seeds (use 100 to match main results)")
    parser.add_argument("--rho", type=float, default=0.8,
                         help="Correlation strength to fix while sweeping k")
    args = parser.parse_args()

    cfg = get_default_config()
    os.makedirs("results", exist_ok=True)

    print(f"STARTING k-SENSITIVITY SWEEP ({args.seeds} seeds, rho={args.rho})")

    # k configurations to test, in order of "how far from paper's default"
    k_configs = [
        {"vr": 1.0, "embb": 1.0},   # homogeneous control -- does asymmetry vanish?
        {"vr": 1.2, "embb": 1.0},   # mild heterogeneity
        {"vr": 1.5, "embb": 1.0},   # paper's current default (reference point)
        {"vr": 2.0, "embb": 1.0},   # stronger heterogeneity
        {"vr": 1.0, "embb": 1.5},   # FLIPPED: now embb is the more efficient slice
    ]

    conditions = [("per_agent", args.rho), ("joint_qp", args.rho)]

    all_results = []
    for k_cfg in k_configs:
        label = f"vr{k_cfg['vr']}_embb{k_cfg['embb']}"
        print(f"\nRunning k-config: {label}")
        cfg_k = replace(cfg, k=k_cfg)
        df = run_experiment(cfg_k, conditions, n_seeds=args.seeds)
        df["k_vr"] = k_cfg["vr"]
        df["k_embb"] = k_cfg["embb"]
        df["k_ratio"] = k_cfg["vr"] / k_cfg["embb"]
        all_results.append(df)

    final_df = pd.concat(all_results, ignore_index=True)
    final_df.to_csv("results/k_sensitivity_sweep.csv", index=False)
    print("\nSaved: results/k_sensitivity_sweep.csv")

    # --- Compute the key metric per k-config: which slice is worse off, how often ---
    # NOTE: embb_penalty_fraction is already computed per-seed in metrics.py as
    # (embb_penalty_greater / budget_violations) for that seed. Seeds with zero
    # violations get embb_penalty_fraction = 0.0 by default (see metrics.py),
    # which would bias a naive mean() downward. We must exclude those seeds
    # (budget_viol_rate == 0) to get the correct "P(eMBB worse | violation occurred)"
    # statistic, matching how the paper's 100% figure was computed.
    print("\n" + "=" * 70)
    print("ASYMMETRY SUMMARY (per_agent shield only, seeds with >=1 violation)")
    print("=" * 70)

    per_agent = final_df[final_df["condition"] == "per_agent"].copy()
    summary_rows = []

    for k_cfg in k_configs:
        subset = per_agent[
            (per_agent["k_vr"] == k_cfg["vr"]) & (per_agent["k_embb"] == k_cfg["embb"])
        ]
        viol_rate = subset["budget_viol_rate"].mean()
        violated_seeds = subset[subset["budget_viol_rate"] > 0]

        n_violated_seeds = len(violated_seeds)
        if n_violated_seeds > 0:
            # Mean of per-seed embb_penalty_fraction, restricted to seeds that
            # actually had violations (this is the correct denominator).
            embb_worse_mean = violated_seeds["embb_penalty_fraction"].mean()
            # Also report how many seeds had *exactly* 100% eMBB-worse, to
            # replicate the paper's discrete claim.
            n_all_embb = (violated_seeds["embb_penalty_fraction"] >= 0.999).sum()
        else:
            embb_worse_mean = float("nan")
            n_all_embb = 0

        row = {
            "k_vr": k_cfg["vr"], "k_embb": k_cfg["embb"],
            "k_ratio": k_cfg["vr"] / k_cfg["embb"],
            "viol_rate": viol_rate,
            "n_violated_seeds": n_violated_seeds,
            "mean_embb_penalty_fraction": embb_worse_mean,
            "n_seeds_100pct_embb_worse": n_all_embb,
            "total_seeds": len(subset),
        }
        summary_rows.append(row)

        print(f"k_vr={k_cfg['vr']:.1f}, k_embb={k_cfg['embb']:.1f} "
              f"(ratio={k_cfg['vr']/k_cfg['embb']:.2f}): "
              f"viol_rate={viol_rate:.3f}, "
              f"violated_seeds={n_violated_seeds}/{len(subset)}, "
              f"mean P(eMBB worse|violated)={embb_worse_mean:.3f}, "
              f"seeds_at_100%={n_all_embb}")

    pd.DataFrame(summary_rows).to_csv("results/k_sensitivity_summary.csv", index=False)
    print("\nSaved: results/k_sensitivity_summary.csv  <-- use this for the paper's sensitivity figure")


if __name__ == "__main__":
    main()