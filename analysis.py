"""Statistical analysis of the experiment results.

Reads CSVs from the 100-seed run and produces:
1. Bootstrap 95% CIs on mean latency
2. Wilcoxon signed-rank test (per_agent vs joint_qp)
3. Mann-Whitney U test (per_agent vs per_agent_ewma)
4. Median + IQR for all metrics
5. QP solver runtime benchmark
6. Formatted LaTeX-ready results table
"""

import time
import numpy as np
import pandas as pd
from scipy import stats


def bootstrap_ci(data, n_boot=10000, alpha=0.05, rng=None):
    """Bootstrap 95% confidence interval for the mean."""
    if rng is None:
        rng = np.random.default_rng(0)
    means = np.array([
        rng.choice(data, size=len(data), replace=True).mean()
        for _ in range(n_boot)
    ])
    lo = np.percentile(means, 100 * alpha / 2)
    hi = np.percentile(means, 100 * (1 - alpha / 2))
    return lo, hi


def main():
    df = pd.read_csv("results/main_experiment.csv")

    print("=" * 70)
    print("STATISTICAL ANALYSIS (100-seed run)")
    print("=" * 70)

    # --- 1. Summary table with median, IQR, mean, stdev, bootstrap CI ---
    print("\n-- 1. Full Summary Table --\n")
    for cond in ["no_shield", "per_agent", "per_agent_ewma", "joint_qp"]:
        for rho in [0.0, 0.8]:
            subset = df[(df["condition"] == cond) & (df["rho"] == rho)]
            if len(subset) == 0:
                continue
            lat_embb = subset["mean_latency_embb"].values
            lat_vr = subset["mean_latency_vr"].values
            viol = subset["budget_viol_rate"].values
            
            ci_lo, ci_hi = bootstrap_ci(lat_embb)
            
            print(f"  {cond:18s} rho={rho:.1f}:")
            print(f"    Budget viol rate:  mean={viol.mean():.4f}  std={viol.std():.4f}")
            print(f"    eMBB latency:      mean={lat_embb.mean():.4f}  std={lat_embb.std():.4f}  "
                  f"median={np.median(lat_embb):.4f}  "
                  f"IQR=[{np.percentile(lat_embb, 25):.3f}, {np.percentile(lat_embb, 75):.3f}]  "
                  f"95% CI=[{ci_lo:.3f}, {ci_hi:.3f}]")
            print(f"    VR latency:        mean={lat_vr.mean():.4f}  std={lat_vr.std():.4f}  "
                  f"median={np.median(lat_vr):.4f}")
            
            if "embb_penalty_fraction" in subset.columns:
                epf = subset["embb_penalty_fraction"].values
                print(f"    eMBB penalty frac:  mean={epf.mean():.4f}")
            print()

    # --- 2. Wilcoxon signed-rank test: per_agent vs joint_qp ---
    print("-- 2. Wilcoxon Signed-Rank Test (per_agent vs joint_qp, rho=0.8) --\n")
    pa = df[(df["condition"] == "per_agent") & (df["rho"] == 0.8)].sort_values("seed")
    jq = df[(df["condition"] == "joint_qp") & (df["rho"] == 0.8)].sort_values("seed")
    
    if len(pa) > 0 and len(jq) > 0:
        stat, p_val = stats.wilcoxon(
            pa["mean_latency_embb"].values,
            jq["mean_latency_embb"].values,
        )
        print(f"  Wilcoxon stat={stat:.2f}, p={p_val:.2e}, n={len(pa)}")
        print(f"  {'SIGNIFICANT' if p_val < 0.01 else 'NOT significant'} at p<0.01")
    print()

    # --- 3. Mann-Whitney U: per_agent vs per_agent_ewma ---
    print("-- 3. Mann-Whitney U Test (per_agent vs per_agent_ewma violations, rho=0.8) --\n")
    pa_viol = df[(df["condition"] == "per_agent") & (df["rho"] == 0.8)]["budget_viol_rate"].values
    ew_viol = df[(df["condition"] == "per_agent_ewma") & (df["rho"] == 0.8)]["budget_viol_rate"].values
    
    if len(pa_viol) > 0 and len(ew_viol) > 0:
        stat, p_val = stats.mannwhitneyu(pa_viol, ew_viol, alternative="greater")
        print(f"  per_agent mean viol: {pa_viol.mean():.4f}")
        print(f"  per_agent_ewma mean viol: {ew_viol.mean():.4f}")
        print(f"  Mann-Whitney U={stat:.2f}, p={p_val:.2e}")
        print(f"  per_agent > per_agent_ewma: {'SIGNIFICANT' if p_val < 0.01 else 'NOT significant'} at p<0.01")
    print()

    # --- 4. Multiplier computation ---
    print("-- 4. Latency Multiplier (per_agent / joint_qp, rho=0.8) --\n")
    if len(pa) > 0 and len(jq) > 0:
        pa_mean = pa["mean_latency_embb"].mean()
        jq_mean = jq["mean_latency_embb"].mean()
        pa_median = pa["mean_latency_embb"].median()
        jq_median = jq["mean_latency_embb"].median()
        print(f"  Mean-based multiplier:   {pa_mean:.4f} / {jq_mean:.4f} = {pa_mean/jq_mean:.2f}x")
        print(f"  Median-based multiplier: {pa_median:.4f} / {jq_median:.4f} = {pa_median/jq_median:.2f}x")
    print()

    # --- 5. QP Solver Runtime ---
    print("-- 5. QP Solver Runtime Benchmark --\n")
    from shields import joint_qp_shield
    b_prop = {"vr": 6.0, "embb": 5.5}
    b_min = {"vr": 0.0, "embb": 0.0}
    b_max = {"vr": 10.0, "embb": 10.0}
    B = 10.0
    
    # Warm up
    for _ in range(10):
        joint_qp_shield(b_prop, B, b_min, b_max)
    
    times = []
    for _ in range(1000):
        t0 = time.perf_counter()
        joint_qp_shield(b_prop, B, b_min, b_max)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)  # ms
    
    times = np.array(times)
    print(f"  QP solve time (2 slices): {times.mean():.3f} +/- {times.std():.3f} ms")
    print(f"  Median: {np.median(times):.3f} ms, 99th pct: {np.percentile(times, 99):.3f} ms")
    print()

    print("=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
