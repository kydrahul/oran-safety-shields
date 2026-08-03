"""Pooled eMBB-asymmetry analysis across k-sensitivity sweep.

Reads existing CSVs (k_sensitivity_sweep.csv, main_experiment.csv) and computes
event-weighted pooled fractions instead of mean-of-per-seed-ratios.

No simulations are run. No existing files are modified.
Output: results/k_pooled_analysis.csv (new file).
"""

import sys
import pandas as pd

T = 200  # windows per episode (locked in config.py line 17)

REQUIRED_COLS = {"budget_viol_rate", "embb_penalty_fraction", "vr_penalty_fraction"}


def check_columns(df: pd.DataFrame, label: str) -> None:
    """Assert required columns exist; print schema on failure."""
    missing = REQUIRED_COLS - set(df.columns)
    if missing:
        print(f"FATAL: {label} is missing columns: {missing}")
        print(f"  Available columns: {df.columns.tolist()}")
        sys.exit(1)
    print(f"  [OK] {label} has required columns")


def compute_pooled(df: pd.DataFrame, group_col: str | None = None) -> pd.DataFrame:
    """Back out event counts from per-seed fractions, pool across seeds."""
    df = df.copy()
    df["budget_violations"] = (df["budget_viol_rate"] * T).round().astype(int)
    df["embb_worse_events"] = (
        df["embb_penalty_fraction"] * df["budget_violations"]
    ).round().astype(int)
    df["vr_worse_events"] = (
        df["vr_penalty_fraction"] * df["budget_violations"]
    ).round().astype(int)
    df["equal_events"] = (
        df["budget_violations"] - df["embb_worse_events"] - df["vr_worse_events"]
    )

    # --- Negative-residual check ---
    bad = df[df["equal_events"] < 0]
    if len(bad) > 0:
        print(f"\n  WARNING: {len(bad)} seed(s) have negative equal_events "
              f"(rounding artifact, max magnitude = {bad['equal_events'].min()})")
        cols = ["seed", "budget_violations", "embb_worse_events",
                "vr_worse_events", "equal_events"]
        if group_col and group_col in df.columns:
            cols = [group_col] + cols
        print(bad[cols].to_string(index=False))
    else:
        print("  [OK] No negative equal_events (residual check passed)")

    if group_col:
        grouped = df.groupby(group_col).agg(
            total_violations=("budget_violations", "sum"),
            total_embb_worse=("embb_worse_events", "sum"),
            total_vr_worse=("vr_worse_events", "sum"),
            total_equal=("equal_events", "sum"),
            n_seeds=("seed", "count"),
            mean_of_ratios_embb=("embb_penalty_fraction", "mean"),
        ).reset_index()
    else:
        grouped = pd.DataFrame([{
            "total_violations": df["budget_violations"].sum(),
            "total_embb_worse": df["embb_worse_events"].sum(),
            "total_vr_worse": df["vr_worse_events"].sum(),
            "total_equal": df["equal_events"].sum(),
            "n_seeds": len(df),
            "mean_of_ratios_embb": df["embb_penalty_fraction"].mean(),
        }])

    grouped["pooled_embb_frac"] = grouped["total_embb_worse"] / grouped["total_violations"]
    grouped["pooled_vr_frac"] = grouped["total_vr_worse"] / grouped["total_violations"]
    grouped["pooled_equal_frac"] = grouped["total_equal"] / grouped["total_violations"]

    # Sum-to-1 check (exact by construction, but verify)
    check = grouped["pooled_embb_frac"] + grouped["pooled_vr_frac"] + grouped["pooled_equal_frac"]
    if not all(abs(c - 1.0) < 1e-9 for c in check):
        print("  WARNING: pooled fractions do not sum to 1.0!")
        print(f"  Sums: {check.values}")
    else:
        print("  [OK] Pooled fractions sum to 1.0 (exact)")

    return grouped


def main():
    print("=" * 70)
    print("POOLED eMBB-ASYMMETRY ANALYSIS")
    print("=" * 70)

    # --- Load and validate schemas ---
    print("\n-- Schema Validation --")
    df_ksweep = pd.read_csv("results/k_sensitivity_sweep.csv")
    check_columns(df_ksweep, "k_sensitivity_sweep.csv")

    df_main = pd.read_csv("results/main_experiment.csv")
    check_columns(df_main, "main_experiment.csv")

    # =================================================================
    # PART A: k-sensitivity sweep — pooled fractions per k_ratio
    # =================================================================
    print("\n-- Part A: k-sensitivity sweep (per_agent, rho=0.8) --")
    ks_pa = df_ksweep[
        (df_ksweep["condition"] == "per_agent") & (df_ksweep["rho"] == 0.8)
    ].copy()
    print(f"  Rows: {len(ks_pa)} (expect 500 = 5 k_configs × 100 seeds)")

    pooled_ksweep = compute_pooled(ks_pa, group_col="k_ratio")

    print("\n  POOLED RESULTS (k-sensitivity sweep):")
    print(pooled_ksweep.to_string(index=False))

    # =================================================================
    # PART B: main_experiment.csv cross-check (k=1.5, rho=0.8)
    # =================================================================
    print("\n\n-- Part B: main_experiment.csv cross-check (per_agent, rho=0.8) --")
    main_pa = df_main[
        (df_main["condition"] == "per_agent") & (df_main["rho"] == 0.8)
    ].copy()
    print(f"  Rows: {len(main_pa)} (expect 100 seeds)")

    pooled_main = compute_pooled(main_pa, group_col=None)
    pooled_main["source"] = "main_experiment.csv (k=1.5)"

    print("\n  POOLED RESULTS (main_experiment.csv, k=1.5, rho=0.8):")
    print(pooled_main.to_string(index=False))

    # =================================================================
    # PART C: Comparison table
    # =================================================================
    print("\n\n-- Part C: Comparison at k_ratio=1.5 --")
    ks_15 = pooled_ksweep[pooled_ksweep["k_ratio"] == 1.5].iloc[0]
    main_15 = pooled_main.iloc[0]

    print(f"  {'Metric':<30s} {'k_sweep (k=1.5)':<20s} {'main_expt (k=1.5)':<20s}")
    print(f"  {'-'*70}")
    print(f"  {'total_violations':<30s} {int(ks_15['total_violations']):<20d} {int(main_15['total_violations']):<20d}")
    print(f"  {'pooled_embb_frac':<30s} {ks_15['pooled_embb_frac']:<20.6f} {main_15['pooled_embb_frac']:<20.6f}")
    print(f"  {'pooled_vr_frac':<30s} {ks_15['pooled_vr_frac']:<20.6f} {main_15['pooled_vr_frac']:<20.6f}")
    print(f"  {'pooled_equal_frac':<30s} {ks_15['pooled_equal_frac']:<20.6f} {main_15['pooled_equal_frac']:<20.6f}")
    print(f"  {'mean_of_ratios_embb':<30s} {ks_15['mean_of_ratios_embb']:<20.6f} {main_15['mean_of_ratios_embb']:<20.6f}")
    print(f"\n  Paper claims: '100% of violation events have eMBB worse'")
    print(f"  Pooled embb_frac from main_experiment.csv = {main_15['pooled_embb_frac']:.6f}")
    match_100 = main_15['pooled_embb_frac'] >= 0.999
    print(f"  Does the 100% claim hold under pooled computation? {'YES' if match_100 else 'NO'}")

    # =================================================================
    # Save
    # =================================================================
    # Combine both results for output
    pooled_ksweep["source"] = "k_sensitivity_sweep"
    combined = pd.concat([pooled_ksweep, pooled_main], ignore_index=True)
    combined.to_csv("results/k_pooled_analysis.csv", index=False)
    print(f"\n  Saved: results/k_pooled_analysis.csv")

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
