"""Phase 7 sanity checks for plot.py.

Generates both figures with 3 seeds for fast visual validation.
"""

from config import get_default_config
from experiment import run_experiment, run_rho_sweep
from plot import plot_main_figure, plot_supplementary_figure


def main():
    cfg = get_default_config()

    print("=" * 70)
    print("PHASE 7 SANITY CHECKS")
    print("=" * 70)

    # --- Generate data for main figure (3 seeds, fast) --------------------
    print("\n-- Generating main figure data (3 seeds) --\n")
    conditions = [
        ("no_shield", 0.0),
        ("no_shield", 0.8),
        ("per_agent", 0.0),
        ("per_agent", 0.8),
        ("joint_qp", 0.0),
        ("joint_qp", 0.8),
    ]
    df_main = run_experiment(cfg, conditions, n_seeds=3)

    # Print aggregated table
    agg = df_main.groupby(["condition", "rho"]).agg({
        "budget_viol_rate": ["mean", "std"],
        "sla_viol_rate_avg": ["mean", "std"],
    }).reset_index()
    print("\n  Aggregated data for main figure:")
    print(agg.to_string(index=False))

    # --- Plot main figure -------------------------------------------------
    print("\n-- Plotting main figure --\n")
    plot_main_figure(df_main, save_path="figures/main_grouped_bar.pdf")

    # --- Generate data for rho sweep (3 seeds, 6 rho values) --------------
    print("\n-- Generating rho-sweep data (3 seeds x 6 rho values) --\n")
    rho_values = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    df_sweep = run_rho_sweep(cfg, rho_values, condition="per_agent", n_seeds=3)

    # Print sweep results
    agg_sweep = df_sweep.groupby("rho").agg({
        "budget_viol_rate": ["mean", "std"],
    }).reset_index()
    print("\n  Rho-sweep results (per_agent):")
    print(agg_sweep.to_string(index=False))

    # Verify monotonic trend
    means = df_sweep.groupby("rho")["budget_viol_rate"].mean()
    print(f"\n  Violation rate at rho=0.0: {means.iloc[0]:.4f}")
    print(f"  Violation rate at rho=1.0: {means.iloc[-1]:.4f}")
    if means.iloc[-1] > means.iloc[0]:
        print("  Trend: increasing with rho  PASS")
    else:
        print("  WARNING: no clear increasing trend (may need more seeds)")

    # --- Plot supplementary figure ----------------------------------------
    print("\n-- Plotting supplementary figure --\n")
    plot_supplementary_figure(df_sweep, save_path="figures/rho_sweep.pdf")

    print("\n" + "=" * 70)
    print("PHASE 7 SANITY CHECKS COMPLETE")
    print("=" * 70)
    print("\nInspect figures/main_grouped_bar.png and figures/rho_sweep.png")


if __name__ == "__main__":
    main()
