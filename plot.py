"""Figure generation for the safe O-RAN slicing paper.

Five figures:
1. Main grouped-bar: budget violation + latency (VR vs eMBB) for 4 conditions
2. Rho-sweep: budget violation vs rho for both factored shields
3. Latency CDF: per-window eMBB latency distribution
4. Time-series trace: queue + budget over 200 windows
5. p_burst sensitivity: violation rate vs burst probability
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


# --- Shared style ---------------------------------------------------------

_CONDITION_LABELS = {
    "no_shield": "No Shield",
    "greedy_shield": "Greedy (Unconstrained)",
    "per_agent": "Factored (Per-Agent)",
    "per_agent_ewma": "Per-Agent (EWMA)",
    "consensus": "Consensus (2-Step)",
    "joint_qp": "Joint QP",
}
_CONDITION_ORDER = ["greedy_shield", "per_agent", "joint_qp"]
_CONDITION_COLORS = {
    "no_shield": "#5B8DEF",      # blue
    "greedy_shield": "#5B8DEF",  # blue (same as no_shield for visual continuity)
    "per_agent": "#EF6C5B",      # red-orange
    "per_agent_ewma": "#F5A623", # amber
    "consensus": "#9b59b6",      # purple
    "joint_qp": "#4ECB71",       # green
}
_RHO_LABELS = {0.0: "Uncorrelated", 0.8: "Correlated"}


def _ci95(series: pd.Series) -> float:
    """95% confidence interval half-width (t-based for small n)."""
    from scipy import stats
    n = len(series)
    if n <= 1:
        return 0.0
    se = series.std(ddof=1) / np.sqrt(n)
    t_crit = stats.t.ppf(0.975, df=n - 1)
    return t_crit * se


def _setup_style():
    """Apply publication-quality matplotlib style."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 10,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


# --- Main figure -----------------------------------------------------------

def plot_main_figure(
    df: pd.DataFrame,
    save_path: str = "figures/main_grouped_bar.pdf",
) -> None:
    """Grouped bar chart with two panels (4 conditions)."""
    _setup_style()

    # Filter to only conditions that exist in the data
    cond_order = [c for c in _CONDITION_ORDER if c in df["condition"].unique()]
    n_bars = len(cond_order)

    agg = df.groupby(["condition", "rho"]).agg(
        budget_mean=("budget_viol_rate", "mean"),
        budget_ci=("budget_viol_rate", _ci95),
        latency_vr_mean=("mean_latency_vr", "mean"),
        latency_vr_ci=("mean_latency_vr", _ci95),
        latency_embb_mean=("mean_latency_embb", "mean"),
        latency_embb_ci=("mean_latency_embb", _ci95),
    ).reset_index()

    rho_values = sorted(df["rho"].unique())
    n_groups = len(rho_values)
    bar_width = 0.18
    x = np.arange(n_groups)

    fig, axes = plt.subplots(2, 1, figsize=(4.8, 4.2), sharey=False)
    ax0, ax1 = axes

    # Panel 0: Budget Violation Rate
    for i, cond in enumerate(cond_order):
        means, cis = [], []
        for rho in rho_values:
            row = agg[(agg["condition"] == cond) & (agg["rho"] == rho)]
            means.append(row["budget_mean"].values[0] if len(row) > 0 else 0)
            cis.append(row["budget_ci"].values[0] if len(row) > 0 else 0)
        offset = (i - (n_bars - 1) / 2) * bar_width
        ax0.bar(x + offset, means, bar_width, yerr=cis, capsize=3,
                label=_CONDITION_LABELS[cond], color=_CONDITION_COLORS[cond],
                edgecolor="white", linewidth=0.5, error_kw={"linewidth": 1.0})

    ax0.set_xticks(x)
    ax0.set_xticklabels([_RHO_LABELS.get(r, f"rho={r}") for r in rho_values])
    ax0.set_ylabel("Budget Violation Rate")
    ax0.set_title("Global Budget Violations")
    ax0.set_ylim(bottom=0)

    # Panel 1: Latency (VR hatched, eMBB solid)
    bar_width_half = bar_width / 2
    for i, cond in enumerate(cond_order):
        offset = (i - (n_bars - 1) / 2) * bar_width
        means_vr, cis_vr, means_embb, cis_embb = [], [], [], []
        for rho in rho_values:
            row = agg[(agg["condition"] == cond) & (agg["rho"] == rho)]
            means_vr.append(row["latency_vr_mean"].values[0] if len(row) > 0 else 0)
            cis_vr.append(row["latency_vr_ci"].values[0] if len(row) > 0 else 0)
            means_embb.append(row["latency_embb_mean"].values[0] if len(row) > 0 else 0)
            cis_embb.append(row["latency_embb_ci"].values[0] if len(row) > 0 else 0)

        ax1.bar(x + offset - bar_width_half/2, means_vr, bar_width_half,
                yerr=cis_vr, capsize=2, color=_CONDITION_COLORS[cond],
                edgecolor="white", linewidth=0.5, hatch="////", alpha=0.7,
                error_kw={"linewidth": 0.8})
        ax1.bar(x + offset + bar_width_half/2, means_embb, bar_width_half,
                yerr=cis_embb, capsize=2, color=_CONDITION_COLORS[cond],
                edgecolor="white", linewidth=0.5, error_kw={"linewidth": 0.8})

    ax1.set_xticks(x)
    ax1.set_xticklabels([_RHO_LABELS.get(r, f"rho={r}") for r in rho_values])
    ax1.set_ylabel("Mean Latency (steps)")
    ax1.set_title("Latency: VR (hatched) vs eMBB (solid)")
    ax1.set_ylim(bottom=0)

    handles, labels = ax0.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=n_bars,
               bbox_to_anchor=(0.5, 1.05), frameon=False, prop={'size': 12})
    plt.tight_layout(rect=[0, 0, 1, 0.93])

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path)
    fig.savefig(save_path.replace(".pdf", ".png"))
    plt.close(fig)
    print(f"  Saved: {save_path} and .png")


# --- Rho-sweep figure -----------------------------------------------------

def plot_supplementary_figure(
    df_sweep: pd.DataFrame,
    save_path: str = "figures/rho_sweep.pdf",
) -> None:
    """Line plot: budget violation rate vs rho for both factored shields."""
    _setup_style()

    fig, ax = plt.subplots(figsize=(4.8, 3.5))

    for cond in ["per_agent"]:
        cond_df = df_sweep[df_sweep["condition"] == cond]
        if len(cond_df) == 0:
            continue
        agg = cond_df.groupby("rho").agg(
            mean=("budget_viol_rate", "mean"),
            ci=("budget_viol_rate", _ci95),
        ).reset_index()

        rho_vals = agg["rho"].values
        means = agg["mean"].values
        cis = agg["ci"].values

        color = _CONDITION_COLORS.get(cond, "#333333")
        label = _CONDITION_LABELS.get(cond, cond)

        ax.plot(rho_vals, means, "o-", color=color, label=label,
                markersize=5, linewidth=1.8)
        ax.fill_between(rho_vals, means - cis, means + cis,
                         alpha=0.2, color=color)

    ax.axhline(y=0, color=_CONDITION_COLORS["joint_qp"],
               linestyle="--", linewidth=1.2, alpha=0.7,
               label=f"{_CONDITION_LABELS['joint_qp']} (reference)")

    ax.set_xlabel(r"Correlation Strength ($\rho$)")
    ax.set_ylabel("Budget Violation Rate")
    ax.set_title("Effect of Traffic Correlation on Budget Violations")
    ax.legend(frameon=False)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(bottom=-0.01)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path)
    fig.savefig(save_path.replace(".pdf", ".png"))
    plt.close(fig)
    print(f"  Saved: {save_path} and .png")


# --- Latency CDF figure ---------------------------------------------------

def plot_latency_cdf(
    traces: dict[str, list[float]],
    save_path: str = "figures/latency_cdf.pdf",
) -> None:
    """CDF of per-window eMBB latency for each condition.
    
    Parameters
    ----------
    traces : dict[str, list[float]]
        Keys are condition names, values are lists of per-window eMBB latencies
        (concatenated across seeds).
    """
    _setup_style()

    fig, ax = plt.subplots(figsize=(5, 3.5))

    for cond in _CONDITION_ORDER:
        if cond not in traces or len(traces[cond]) == 0:
            continue
        data = np.sort(traces[cond])
        cdf = np.arange(1, len(data) + 1) / len(data)
        color = _CONDITION_COLORS.get(cond, "#333333")
        label = _CONDITION_LABELS.get(cond, cond)
        ax.plot(data, cdf, color=color, label=label, linewidth=1.5)

        # Mark median
        med = np.median(data)
        ax.axvline(med, color=color, linestyle=":", alpha=0.5, linewidth=0.8)

    ax.set_xlabel("eMBB Latency (steps)")
    ax.set_ylabel("CDF")
    ax.set_title(r"eMBB Latency Distribution ($\rho=0.8$)")
    ax.legend(frameon=False, loc="lower right")
    ax.set_xlim(left=0)
    ax.set_ylim(0, 1.02)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path)
    fig.savefig(save_path.replace(".pdf", ".png"))
    plt.close(fig)
    print(f"  Saved: {save_path} and .png")


# --- Time-series trace figure ---------------------------------------------

def plot_time_series(
    traces: dict[str, dict],
    B: float = 10.0,
    save_path: str = "figures/time_series.pdf",
) -> None:
    """Time-series of queues and budget for one representative seed.
    
    Parameters
    ----------
    traces : dict[str, dict]
        Keys are condition names, values are trace dicts with keys like
        "q_vr", "q_embb", "b_sum", "L_vr", "L_embb".
    """
    _setup_style()

    fig, axes = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
    ax_q, ax_b = axes

    T = None
    for cond in ["per_agent", "joint_qp"]:
        if cond not in traces:
            continue
        tr = traces[cond]
        t_arr = np.arange(len(tr["q_vr"]))
        T = len(t_arr)
        color = _CONDITION_COLORS[cond]
        label = _CONDITION_LABELS[cond]

        # Queue lengths (eMBB only for clarity)
        ax_q.plot(t_arr, tr["q_embb"], color=color, label=f"{label} eMBB",
                  linewidth=1.0, alpha=0.8)

        # Budget sum
        ax_b.plot(t_arr, tr["b_sum"], color=color, label=label,
                  linewidth=1.0, alpha=0.8)

        # Mark violations
        viols = np.array(tr["b_sum"]) > B + 1e-9
        if viols.any():
            ax_b.scatter(t_arr[viols], np.array(tr["b_sum"])[viols],
                        color=color, marker="x", s=15, zorder=5)

    ax_b.axhline(y=B, color="black", linestyle="--", linewidth=1.0,
                 alpha=0.6, label=f"Budget B={B}")

    ax_q.set_ylabel("eMBB Queue Length")
    ax_q.set_title("Queue Dynamics and Budget Usage (Seed 0)")
    ax_q.legend(frameon=False, fontsize=8)

    ax_b.set_ylabel(r"$\sum b_s$ (Total Allocation)")
    ax_b.set_xlabel("Decision Window (t)")
    ax_b.legend(frameon=False, fontsize=8)
    if T:
        ax_b.set_xlim(0, T)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path)
    fig.savefig(save_path.replace(".pdf", ".png"))
    plt.close(fig)
    print(f"  Saved: {save_path} and .png")


# --- p_burst sensitivity figure -------------------------------------------

def plot_pburst_sensitivity(
    df: pd.DataFrame,
    save_path: str = "figures/pburst_sensitivity.pdf",
) -> None:
    """Line plot: violation rate vs p_burst for both factored shields."""
    _setup_style()

    fig, ax = plt.subplots(figsize=(5, 3.5))

    for cond in ["per_agent", "per_agent_ewma"]:
        cond_df = df[df["condition"] == cond]
        if len(cond_df) == 0:
            continue
        agg = cond_df.groupby("p_burst").agg(
            mean=("budget_viol_rate", "mean"),
            ci=("budget_viol_rate", _ci95),
        ).reset_index()

        x = agg["p_burst"].values
        means = agg["mean"].values
        cis = agg["ci"].values

        color = _CONDITION_COLORS.get(cond, "#333333")
        label = _CONDITION_LABELS.get(cond, cond)

        ax.plot(x, means, "o-", color=color, label=label,
                markersize=5, linewidth=1.8)
        ax.fill_between(x, means - cis, means + cis, alpha=0.2, color=color)

    ax.set_xlabel("Burst Probability ($p_{burst}$)")
    ax.set_ylabel("Budget Violation Rate")
    ax.set_title(r"Sensitivity to Burst Frequency ($\rho=0.8$)")
    ax.legend(frameon=False)
    ax.set_ylim(bottom=-0.01)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path)
    fig.savefig(save_path.replace(".pdf", ".png"))
    plt.close(fig)
    print(f"  Saved: {save_path} and .png")

# --- Advanced plots -------------------------------------------------------

def plot_latency_boxplot(
    df: pd.DataFrame,
    save_path: str = "figures/latency_boxplot.pdf"
) -> None:
    """Violin plot of latency penalty to show distribution instead of just median/mean."""
    _setup_style()
    fig, ax = plt.subplots(figsize=(4.8, 3.5))
    
    df_sub = df[df["rho"] == 0.8].copy()
    if len(df_sub) == 0:
        return
        
    cond_order = [c for c in _CONDITION_ORDER if c in df_sub["condition"].unique()]
    
    melted = df_sub.melt(
        id_vars=["condition"], 
        value_vars=["mean_latency_vr", "mean_latency_embb"],
        var_name="slice", 
        value_name="latency"
    )
    melted["slice"] = melted["slice"].map({"mean_latency_vr": "VR", "mean_latency_embb": "eMBB"})
    
    sns.violinplot(
        data=melted, x="condition", y="latency", hue="slice", 
        split=True, inner="quartile", ax=ax, palette=["#3498db", "#e74c3c"],
        order=cond_order
    )
    
    ax.set_ylabel("Mean Latency (steps)")
    ax.set_xlabel("Condition")
    ax.set_title(r"Latency Distribution under Correlated Traffic ($\rho=0.8$)")
    ax.set_xticklabels([_CONDITION_LABELS.get(c, c) for c in cond_order])
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path)
    fig.savefig(save_path.replace(".pdf", ".png"))
    plt.close(fig)
    print(f"  Saved: {save_path} and .png")

def plot_2d_heatmap(
    df: pd.DataFrame,
    save_path: str = "figures/latency_heatmap.pdf"
) -> None:
    """Heatmap for the 2D sweep (Scheduler vs Correlation rho)."""
    _setup_style()
    
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    
    pivot_vr = df.pivot_table(index="mac_scheduler", columns="rho", values="mean_latency_vr", aggfunc="mean")
    pivot_embb = df.pivot_table(index="mac_scheduler", columns="rho", values="mean_latency_embb", aggfunc="mean")
    
    sns.heatmap(pivot_vr, ax=axes[0], cmap="Blues", annot=True, fmt=".2f", cbar_kws={'label': 'VR Latency'})
    axes[0].set_title("VR Mean Latency")
    axes[0].set_xlabel(r"Correlation Strength ($\rho$)")
    axes[0].set_ylabel("MAC Scheduler")
    
    sns.heatmap(pivot_embb, ax=axes[1], cmap="Reds", annot=True, fmt=".2f", cbar_kws={'label': 'eMBB Latency'})
    axes[1].set_title("eMBB Mean Latency")
    axes[1].set_xlabel(r"Correlation Strength ($\rho$)")
    axes[1].set_ylabel("MAC Scheduler")
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path)
    fig.savefig(save_path.replace(".pdf", ".png"))
    plt.close(fig)
    print(f"  Saved: {save_path} and .png")
