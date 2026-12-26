"""Delay-aware factored shields versus the paper factored cap and Joint-QP."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim"))

from config import get_default_config
from ext_experiment import run_ext_grid

OUT = ROOT / "experiments" / "results"
OUT.mkdir(parents=True, exist_ok=True)

CONDS = [
    "unshielded",
    "per_agent",
    "delay_aware",
    "uptrend",
    "peak_hold",
    "mild_margin",
    "margin_caps",
    "factored_repair",
    "joint_qp",
]


def summarise(df):
    rows = []
    for cond in CONDS:
        g = df[df.condition == cond]
        tot_e = g.penalty_count_embb.sum()
        tot_v = g.penalty_count_vr.sum()
        tot_q = g.penalty_count_equal.sum()
        tv = tot_e + tot_v + tot_q
        rows.append({
            "condition": cond,
            "viol": float(g.budget_viol_rate.mean()),
            "viol_std": float(g.budget_viol_rate.std(ddof=1)),
            "embb_worse_pooled": float(tot_e / tv) if tv else 0.0,
            "util": float(g.resource_utilization.mean()),
            "lat_vr": float(g.mean_latency_vr.mean()),
            "lat_embb": float(g.mean_latency_embb.mean()),
            "p95_vr": float(g.p95_latency_vr.mean()),
            "p95_embb": float(g.p95_latency_embb.mean()),
            "sla_avg": float(g.sla_miss_avg.mean()),
            "sla_vr": float(g.sla_miss_vr.mean()),
            "sla_embb": float(g.sla_miss_embb.mean()),
            "repair_rate": float(g.repair_rate.mean()) if "repair_rate" in g else 0.0,
        })
    return rows


def main():
    cfg = get_default_config()
    print("delay-aware grid, 100 seeds", flush=True)
    df = run_ext_grid(cfg, CONDS, n_seeds=100, lag_mode="paper")
    df.to_csv(OUT / "delay_aware.csv", index=False)
    rows = summarise(df)
    (OUT / "delay_summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    for row in rows:
        print(
            f"{row['condition']:16s} viol={100*row['viol']:.2f}%  "
            f"embb_worse={100*row['embb_worse_pooled']:.1f}%  "
            f"util={100*row['util']:.1f}%  "
            f"sla={100*row['sla_avg']:.2f}%  "
            f"repair={100*row['repair_rate']:.2f}%",
            flush=True,
        )
    print("Wrote", OUT / "delay_summary.json", flush=True)


if __name__ == "__main__":
    main()
