"""Build extended-paper figures from the new experiment summaries."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
RES = CODE / "experiments" / "results"
FIG = ROOT / "paper" / "followup" / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=160)
    plt.close(fig)


def lag_figure():
    data = json.loads((RES / "lag_summary.json").read_text(encoding="utf-8"))
    labels = ["Symmetric\nlag-1", "Paper\nlag-2", "Uniform\n{1,2,3}", "Two-state\n{2,3}"]
    keys = ["symmetric", "paper_lag2", "uniform_1_2_3", "twostate_2_3"]
    fact = []
    qp = []
    for k in keys:
        rows = {r["condition"]: r for r in data[k]}
        fact.append(100 * rows["per_agent"]["viol"])
        qp.append(100 * rows["joint_qp"]["viol"])
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.bar(x - 0.18, fact, 0.36, label="Factored", color="#d97706")
    ax.bar(x + 0.18, qp, 0.36, label="Joint-QP", color="#0f766e")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Budget violation rate (%)")
    ax.set_ylim(0, 25)
    ax.legend(frameon=False)
    ax.set_title("Violations under fixed and time-varying cross-slice lag")
    _save(fig, "lag_modes.png")


def sla_figure():
    data = json.loads((RES / "sla_summary.json").read_text(encoding="utf-8"))
    conds = ["unshielded", "per_agent", "joint_qp"]
    names = ["Unshielded", "Factored", "Joint-QP"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=False)
    for ax, load, title in (
        (axes[0], "default", "Default load"),
        (axes[1], "busy", "Busy cell, load x1.35"),
    ):
        rows = {r["condition"]: r for r in data["loads"][load]["rows"]}
        vals = [100 * rows[c]["sla_avg"] for c in conds]
        ax.bar(names, vals, color=["#64748b", "#d97706", "#0f766e"])
        ax.set_title(title)
        ax.set_ylabel("Mean SLA miss rate (%)")
    fig.suptitle("SLA misses at 20 ms VR / 50 ms eMBB caps", y=1.02)
    _save(fig, "sla_miss.png")


def b50_figure():
    data = json.loads((RES / "b50_summary.json").read_text(encoding="utf-8"))
    rows = {r["condition"]: r for r in data["b50_synthetic"]}
    names = ["Unshielded", "Factored", "Joint-QP"]
    conds = ["unshielded", "per_agent", "joint_qp"]
    viol = [100 * rows[c]["viol"] for c in conds]
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    ax.bar(names, viol, color=["#64748b", "#d97706", "#0f766e"])
    ax.set_ylabel("Budget violation rate (%)")
    ax.set_title("B=50 integer-PRB synthetic cell")
    ax.set_ylim(0, 30)
    _save(fig, "b50_violations.png")


def delay_figure():
    data = json.loads((RES / "delay_summary.json").read_text(encoding="utf-8"))
    rows = {r["condition"]: r for r in data}
    names = ["Factored", "Peak-hold", "Mild margin", "Burst margin", "Repair", "Joint-QP"]
    conds = [
        "per_agent",
        "peak_hold",
        "mild_margin",
        "margin_caps",
        "factored_repair",
        "joint_qp",
    ]
    viol = [100 * rows[c]["viol"] for c in conds]
    sla = [100 * rows[c]["sla_avg"] for c in conds]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.8))
    axes[0].bar(names, viol, color="#d97706")
    axes[0].set_ylabel("Budget violation rate (%)")
    axes[0].set_title("Safety")
    axes[1].bar(names, sla, color="#0f766e")
    axes[1].set_ylabel("Mean SLA miss rate (%)")
    axes[1].set_title("SLA, 20 ms / 50 ms")
    for ax in axes:
        ax.tick_params(axis="x", labelrotation=28)
        for label in ax.get_xticklabels():
            label.set_horizontalalignment("right")
    fig.suptitle("Local delay compensation versus joint repair", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG / "delay_aware.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    lag_figure()
    sla_figure()
    b50_figure()
    delay_figure()
    print("Wrote figures to", FIG)
