"""Build all Version 1 figures from the generated V1 CSV/JSON outputs.

Usage:
    python code/experiments/v1/build_v1_figures.py

Every plotted value comes from files produced by ``run_v1.py``; no numbers
are hard-coded in the figures.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

V1_DIR = Path(__file__).resolve().parent
CODE_DIR = V1_DIR.parents[1]
SIM_DIR = CODE_DIR / "sim"
if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))

from stats import bootstrap_ratio_ci  # noqa: E402

RESULTS_DIR = V1_DIR / "results"
FIGURES_DIR = V1_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

COLORS = {
    "unshielded": "#64748b",
    "per_agent": "#d97706",
    "joint_qp": "#0f766e",
    "lag2_original": "#d97706",
    "lag1": "#0f766e",
    "current": "#7c3aed",
    "vr": "#0284c7",
    "embb": "#dc2626",
}
CAT_COLORS = {
    "stale_cross_only": "#2563eb",
    "own_demand_only": "#d97706",
    "combined": "#7c3aed",
}
CAT_LABELS = {
    "stale_cross_only": "Stale cross-slice only",
    "own_demand_only": "Own-demand residual",
    "combined": "Combined",
}
SCENARIO_LABELS = {
    "lag2_original": "C: original cross lag-2",
    "lag1": "B: cross lag-1 (matched)",
    "current": "A: current cross (oracle)",
}

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 110,
        "savefig.dpi": 200,
    }
)


def _save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / name, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {name}")


def _err(y, lo, hi):
    return np.vstack([np.maximum(y - lo, 0.0), np.maximum(hi - y, 0.0)])


def load_data():
    per_seed = pd.read_csv(RESULTS_DIR / "per_agent_per_seed.csv")
    viol = pd.read_csv(RESULTS_DIR / "per_agent_violations.csv")
    rho_stats = pd.read_csv(RESULTS_DIR / "per_agent_rho_stats.csv").sort_values("rho")
    attr = pd.read_csv(RESULTS_DIR / "attribution_stats.csv")
    scen = pd.read_csv(RESULTS_DIR / "attribution_scenarios.csv")
    stats = json.loads((RESULTS_DIR / "statistical_report.json").read_text(encoding="utf-8"))
    return per_seed, viol, rho_stats, attr, scen, stats


def fig_baseline_rates(stats, rho_stats) -> None:
    order = ["unshielded", "per_agent", "joint_qp"]
    labels = ["Unshielded\n(greedy $q/k$)", "Factored\n(lag-2 cross)", "Joint-QP\n(feasible projection)"]
    vals, lo, hi, cols = [], [], [], []
    for cond in order:
        ci = stats["baseline"][cond]["viol_rate"]
        vals.append(100.0 * ci["point"])
        lo.append(100.0 * ci["ci_low"])
        hi.append(100.0 * ci["ci_high"])
        cols.append(COLORS[cond])
    vals, lo, hi = map(np.asarray, (vals, lo, hi))
    fig, ax = plt.subplots(figsize=(6.4, 3.7))
    ax.bar(labels, vals, color=cols, width=0.62, zorder=2)
    ax.errorbar(
        labels, vals, yerr=_err(vals, lo, hi), fmt="none", ecolor="#111827",
        elinewidth=1.2, capsize=4, zorder=3,
    )
    for i, (v, l, h) in enumerate(zip(vals, lo, hi)):
        text = f"{v:.2f}%" if abs(h - l) < 1e-9 else f"{v:.2f}%\n[{l:.2f}, {h:.2f}]"
        ax.text(i, max(h, v) + 0.6, text, ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, max(hi) + 6.0)
    ax.set_ylabel("Budget violation rate (%)")
    ax.set_title(r"Baseline budget violation rates at $\rho=0.8$ (seed-level 95% CI)")
    ax.text(
        0.99, 0.97, "Joint-QP = 0% by optimisation constraint",
        transform=ax.transAxes, ha="right", va="top", fontsize=8, color="#374151",
    )
    _save(fig, "fig_baseline_rates_ci.png")


def fig_overshoot_hist(viol, rho=0.8) -> None:
    v = viol[np.isclose(viol.rho, rho)]
    abs_over = v["abs_overshoot"].to_numpy()
    B = float(v["B"].iloc[0])
    mean_abs = abs_over.mean()
    median_abs = np.median(abs_over)
    p95 = np.percentile(abs_over, 95)
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    ax.hist(abs_over, bins=50, color="#f59e0b", edgecolor="white", linewidth=0.5, zorder=2)
    ax.axvline(mean_abs, color="#b91c1c", ls="--", lw=1.6,
               label=f"Mean = {mean_abs:.2f} PRB ({100*mean_abs/B:.1f}% of B)")
    ax.axvline(median_abs, color="#111827", ls="-", lw=1.4,
               label=f"Median = {median_abs:.2f} PRB ({100*median_abs/B:.1f}% of B)")
    ax.set_xlabel("Absolute overshoot, $S - B$ (PRBs)")
    ax.set_ylabel("Violating windows")
    ax.set_title(
        rf"Absolute PRB overshoot at $\rho={rho:.1f}$ (factored shield, "
        f"{len(v):,} violating windows, 100 seeds)"
    )
    ax.legend(frameon=False, loc="upper right")
    ax.text(
        0.99, 0.62,
        f"95th pct = {p95:.2f} PRB ({100*p95/B:.1f}% of B)\nMax = {abs_over.max():.2f} PRB",
        transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color="#374151",
    )
    _save(fig, "fig_overshoot_abs_hist.png")


def fig_norm_hist(viol, rho=0.8) -> None:
    v = viol[np.isclose(viol.rho, rho)]
    norm_pct = 100.0 * v["norm_overshoot"].to_numpy()
    mean_n = norm_pct.mean()
    med_n = np.median(norm_pct)
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    ax.hist(norm_pct, bins=50, color="#fb923c", edgecolor="white", linewidth=0.5, zorder=2)
    ax.axvline(mean_n, color="#b91c1c", ls="--", lw=1.6, label=f"Mean = {mean_n:.1f}% of B")
    ax.axvline(med_n, color="#111827", ls="-", lw=1.4, label=f"Median = {med_n:.1f}% of B")
    ax.set_xlabel("Normalised overshoot, $(S - B) / B$ (%)")
    ax.set_ylabel("Violating windows")
    ax.set_title(rf"Normalised overshoot severity at $\rho={rho:.1f}$ (factored shield)")
    ax.legend(frameon=False, loc="upper right")
    _save(fig, "fig_overshoot_norm_hist.png")


def fig_scaling_dist(viol, rho=0.8) -> None:
    v = viol[np.isclose(viol.rho, rho)]
    f = v["mac_scaling_factor"].to_numpy()
    mean_f, med_f = f.mean(), np.median(f)
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    ax.hist(f, bins=50, color="#14b8a6", edgecolor="white", linewidth=0.5, zorder=2)
    ax.axvline(mean_f, color="#b91c1c", ls="--", lw=1.6, label=f"Mean f = {mean_f:.3f}")
    ax.axvline(med_f, color="#111827", ls="-", lw=1.4, label=f"Median f = {med_f:.3f}")
    ax.axvline(1.0, color="#6b7280", ls=":", lw=1.1, label="f = 1 (no scale-down)")
    ax.set_xlabel("MAC proportional scaling factor, $f = B / \\sum_s b_s$")
    ax.set_ylabel("Violating windows")
    ax.set_title(rf"MAC scaling factor at violating windows ($\rho={rho:.1f}$, factored shield)")
    ax.legend(frameon=False, loc="upper left")
    _save(fig, "fig_mac_scaling_factor_dist.png")


def fig_latency_dist(viol, rho=0.8) -> None:
    v = viol[np.isclose(viol.rho, rho)]
    vr = v["delta_L_vr_ms"].to_numpy()
    embb = v["delta_L_embb_ms"].to_numpy()
    hi = max(vr.max(), embb.max())
    bins = np.linspace(0.0, hi, 55)
    fig, ax = plt.subplots(figsize=(6.8, 3.9))
    ax.hist(vr, bins=bins, histtype="stepfilled", alpha=0.40, color=COLORS["vr"],
            edgecolor=COLORS["vr"], linewidth=1.2,
            label=f"VR: mean {vr.mean():.2f} ms, median {np.median(vr):.2f} ms")
    ax.hist(embb, bins=bins, histtype="stepfilled", alpha=0.40, color=COLORS["embb"],
            edgecolor=COLORS["embb"], linewidth=1.2,
            label=f"eMBB: mean {embb.mean():.2f} ms, median {np.median(embb):.2f} ms")
    ax.axvline(vr.mean(), color=COLORS["vr"], ls="--", lw=1.4)
    ax.axvline(embb.mean(), color=COLORS["embb"], ls="--", lw=1.4)
    ax.set_xlabel("Incremental MAC-layer latency penalty $\\Delta L_s$ (ms)")
    ax.set_ylabel("Violating windows")
    ax.set_title(
        rf"Incremental latency penalties at violating windows ($\rho={rho:.1f}$, "
        f"n={len(v):,})"
    )
    ax.legend(frameon=False, loc="upper right")
    _save(fig, "fig_incremental_latency_dist.png")


def fig_summary_by_rho(rho_stats) -> None:
    rho = rho_stats["rho"].to_numpy()
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.2))
    specs = [
        (axes[0, 0], "mean_abs_overshoot_viol", "Mean absolute overshoot (PRBs)",
         "Mean overshoot severity"),
        (axes[0, 1], "mean_norm_overshoot_viol", "Mean normalised overshoot (% of B)",
         "Normalised overshoot"),
        (axes[1, 0], "mean_mac_scaling_factor_viol", "Mean MAC scaling factor $f$",
         "MAC scale-down"),
    ]
    for ax, col, ylabel, title in specs:
        y = rho_stats[col].to_numpy()
        lo = rho_stats[f"{col}_ci_low"].to_numpy()
        hi = rho_stats[f"{col}_ci_high"].to_numpy()
        if col == "mean_norm_overshoot_viol":
            y, lo, hi = 100.0 * y, 100.0 * lo, 100.0 * hi
        ax.errorbar(rho, y, yerr=_err(y, lo, hi), marker="o", color=COLORS["per_agent"],
                    capsize=3, lw=1.4, ms=4.5)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xlabel(r"Traffic correlation $\rho$")
        ax.set_xticks(rho)
        ax.set_xlim(-0.06, 1.06)

    ax = axes[1, 1]
    for key, col, label in [
        ("vr", "mean_delta_L_vr_viol_ms", "VR"),
        ("embb", "mean_delta_L_embb_viol_ms", "eMBB"),
    ]:
        y = rho_stats[col].to_numpy()
        lo = rho_stats[f"{col}_ci_low"].to_numpy()
        hi = rho_stats[f"{col}_ci_high"].to_numpy()
        ax.errorbar(rho, y, yerr=_err(y, lo, hi), marker="o", capsize=3, lw=1.4, ms=4.5,
                    color=COLORS[key], label=label)
    ax.set_title("Incremental latency at violations")
    ax.set_ylabel(r"Mean $\Delta L_s$ at violating windows (ms)")
    ax.set_xlabel(r"Traffic correlation $\rho$")
    ax.set_xticks(rho)
    ax.set_xlim(-0.06, 1.06)
    ax.legend(frameon=False)

    fig.suptitle("Overshoot severity across traffic correlation (factored shield, 95% seed-bootstrap CI)",
                 fontsize=12, y=1.01)
    _save(fig, "fig_overshoot_summary_by_rho.png")


def fig_distributions_by_rho(viol, rho_values) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.2))
    panels = [
        (axes[0, 0], "abs_overshoot", 1.0, "Absolute overshoot (PRBs)", "Absolute overshoot"),
        (axes[0, 1], "norm_overshoot", 100.0, "Normalised overshoot (% of B)", "Normalised overshoot"),
        (axes[1, 0], "mac_scaling_factor", 1.0, "MAC scaling factor $f$", "MAC scaling factor"),
        (axes[1, 1], "delta_L_embb_ms", 1.0, r"$\Delta L_{\mathrm{eMBB}}$ (ms)", "eMBB incremental latency"),
    ]
    for ax, col, scale, ylabel, title in panels:
        data = [scale * viol.loc[np.isclose(viol.rho, r), col].to_numpy() for r in rho_values]
        bp = ax.boxplot(
            data, positions=rho_values, widths=0.12, patch_artist=True,
            showfliers=True, flierprops=dict(marker=".", markersize=2.5, alpha=0.35,
                                             markerfacecolor="#6b7280", markeredgecolor="none"),
            medianprops=dict(color="#111827", linewidth=1.3),
            whiskerprops=dict(color="#4b5563", linewidth=0.9),
            capprops=dict(color="#4b5563", linewidth=0.9),
        )
        for patch in bp["boxes"]:
            patch.set_facecolor("#fcd34d")
            patch.set_edgecolor("#92400e")
            patch.set_alpha(0.85)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xlabel(r"Traffic correlation $\rho$")
        ax.set_xticks(rho_values)
        ax.set_xlim(-0.06, 1.06)
    fig.suptitle("Overshoot and latency distributions across traffic correlation (violating windows only)",
                 fontsize=12, y=1.01)
    _save(fig, "fig_overshoot_distributions_by_rho.png")


def fig_scenario_rates(scen, rho_values) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    order = ["lag2_original", "lag1", "current"]
    for sc in order:
        sub = scen[scen.scenario == sc].sort_values("rho")
        y = 100.0 * sub["viol_rate"].to_numpy()
        lo = 100.0 * sub["viol_rate_ci_low"].to_numpy()
        hi = 100.0 * sub["viol_rate_ci_high"].to_numpy()
        ax.errorbar(
            sub["rho"], y, yerr=_err(y, lo, hi), marker="o", capsize=3, lw=1.5, ms=5,
            color=COLORS[sc], label=SCENARIO_LABELS[sc],
        )
    ax.set_xlabel(r"Traffic correlation $\rho$")
    ax.set_ylabel("Budget violation rate (%)")
    ax.set_xticks(rho_values)
    ax.set_xlim(-0.06, 1.06)
    ax.set_ylim(-0.8, max(30.0, 100.0 * scen["viol_rate_ci_high"].max() + 3.0))
    ax.legend(frameon=False, loc="upper left")
    ax.text(
        0.99, 0.03,
        "B (lag-1) = 0 by construction:\ncaps sum identically to B",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5, color="#374151",
    )
    ax.set_title("Paired counterfactual violation rates (same baseline trajectory, 95% CI)")
    _save(fig, "fig_counterfactual_scenario_rates.png")


def fig_attribution_breakdown(attr, rho_values) -> None:
    order = ["stale_cross_only", "own_demand_only", "combined"]
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.0))
    ax = axes[0]
    sub = attr[np.isclose(attr.rho, 0.8)].set_index("category").loc[order]
    y = np.arange(len(order))
    share = 100.0 * sub["share"].to_numpy()
    lo = 100.0 * sub["share_ci_low"].to_numpy()
    hi = 100.0 * sub["share_ci_high"].to_numpy()
    ax.barh(y, share, color=[CAT_COLORS[c] for c in order], height=0.58, zorder=2)
    ax.errorbar(share, y, xerr=_err(share, lo, hi), fmt="none", ecolor="#111827",
                capsize=3, lw=1.1, zorder=3)
    for i, (s, l, h, n) in enumerate(zip(share, lo, hi, sub["n_events"].to_numpy())):
        ax.text(min(h + 2.0, 105.0), i, f"{s:.1f}%  (n={int(n):,})", va="center", fontsize=9)
    ax.set_yticks(y, [CAT_LABELS[c] for c in order])
    ax.invert_yaxis()
    ax.set_xlim(0, 110)
    ax.set_xlabel("Share of original violating windows (%)")
    ax.set_title(r"Attribution at $\rho=0.8$ (95% seed-bootstrap CI)")

    ax = axes[1]
    pivot = attr.pivot(index="rho", columns="category", values="share").reindex(rho_values)
    x = np.arange(len(rho_values))
    bottom = np.zeros(len(rho_values))
    for cat in order:
        vals = 100.0 * pivot[cat].to_numpy()
        ax.bar(x, vals, bottom=bottom, color=CAT_COLORS[cat], label=CAT_LABELS[cat], width=0.62,
               zorder=2)
        bottom += vals
    ax.set_xticks(x, [f"{r:.1f}" for r in rho_values])
    ax.set_ylim(0, 100)
    ax.set_xlabel(r"Traffic correlation $\rho$")
    ax.set_ylabel("Share of original violating windows (%)")
    ax.set_title("Attribution breakdown across correlation")
    ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.suptitle("Counterfactual attribution of original lag-2 budget violations", fontsize=12, y=1.02)
    _save(fig, "fig_attribution_breakdown.png")


def fig_stale_contribution(viol, rho_stats, rho_values) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1))
    ax = axes[0]
    rho = rho_stats["rho"].to_numpy()
    c_rate = 100.0 * rho_stats["viol_rate"].to_numpy()
    stale_only_rate = 100.0 * rho_stats["viol_rate"].to_numpy() * rho_stats["stale_cross_share"].to_numpy()
    persist_rate = 100.0 * rho_stats["viol_rate"].to_numpy() * rho_stats["persist_current_share"].to_numpy()
    width = 0.11
    ax.bar(rho, stale_only_rate, width=width, color=CAT_COLORS["stale_cross_only"],
           label="Lag-2 violation eliminated by current cross", zorder=2)
    ax.bar(rho, persist_rate, width=width, bottom=stale_only_rate,
           color=CAT_COLORS["own_demand_only"],
           label="Lag-2 violation persisting under current cross", zorder=2)
    cur = rho_stats["viol_rate_current"].to_numpy() * 100.0
    cur_lo = rho_stats["viol_rate_current_ci_low"].to_numpy() * 100.0
    cur_hi = rho_stats["viol_rate_current_ci_high"].to_numpy() * 100.0
    ax.errorbar(rho, cur, yerr=_err(cur, cur_lo, cur_hi), color=COLORS["current"], marker="s",
                ms=4.5, capsize=3, lw=1.3, label="A: total current-cross violations", zorder=4)
    ax.plot(rho, 100.0 * rho_stats["viol_rate_current_only"].to_numpy(), color="#4c1d95",
            marker="^", ms=4.5, ls="--", lw=1.2, label="Current-cross violations absent in lag-2", zorder=4)
    ax.plot(rho, 100.0 * rho_stats["viol_rate_lag1"].to_numpy(), color=COLORS["lag1"],
            marker="o", ms=4.5, ls="-", lw=1.4, label="B: lag-1 violations (= 0 by construction)", zorder=4)
    ax.set_xticks(rho_values)
    ax.set_xlim(-0.06, 1.06)
    ax.set_xlabel(r"Traffic correlation $\rho$")
    ax.set_ylabel("Violation rate (% of windows)")
    ax.set_title("Stale-information contribution to the violation rate")
    ax.legend(frameon=False, fontsize=7.6, loc="upper left")

    ax = axes[1]
    order = ["stale_cross_only", "own_demand_only", "combined"]
    v = viol[np.isclose(viol.rho, 0.8)]
    means, lows, highs, ns = [], [], [], []
    for cat in order:
        sub = v[v.attribution_category == cat]
        ns.append(len(sub))
        grp = sub.groupby("seed")["abs_overshoot"].agg(["sum", "count"])
        grp = grp.reindex(sorted(viol["seed"].unique()), fill_value=0)
        ci = bootstrap_ratio_ci(grp["sum"].to_numpy(), grp["count"].to_numpy(),
                                name=f"overshoot_severity_{cat}")
        means.append(ci["point"])
        lows.append(ci["ci_low"])
        highs.append(ci["ci_high"])
    means, lows, highs = map(np.asarray, (means, lows, highs))
    x = np.arange(len(order))
    ax.bar(x, means, color=[CAT_COLORS[c] for c in order], width=0.58, zorder=2)
    ax.errorbar(x, means, yerr=_err(means, lows, highs), fmt="none", ecolor="#111827",
                capsize=3, lw=1.1, zorder=3)
    for i, (m, n) in enumerate(zip(means, ns)):
        ax.text(i, m + 0.12, f"n={n:,}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x, [CAT_LABELS[c] for c in order])
    ax.set_ylabel(r"Mean absolute overshoot at $\rho=0.8$ (PRBs)")
    ax.set_title("Severity by attributed cause (95% seed-bootstrap CI)")
    fig.suptitle("How much do stale cross-slice estimates and own-demand changes contribute?",
                 fontsize=12, y=1.02)
    _save(fig, "fig_stale_information_contribution.png")


def main() -> int:
    print("Building V1 figures...", flush=True)
    per_seed, viol, rho_stats, attr, scen, stats = load_data()
    rho_values = sorted(per_seed["rho"].unique().tolist())
    fig_baseline_rates(stats, rho_stats)
    fig_overshoot_hist(viol)
    fig_norm_hist(viol)
    fig_scaling_dist(viol)
    fig_latency_dist(viol)
    fig_summary_by_rho(rho_stats)
    fig_distributions_by_rho(viol, rho_values)
    fig_scenario_rates(scen, rho_values)
    fig_attribution_breakdown(attr, rho_values)
    fig_stale_contribution(viol, rho_stats, rho_values)
    print(f"Wrote 10 figures to {FIGURES_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
