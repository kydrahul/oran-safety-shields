"""E2: p95 latency and SLA misses at default load, then a busy-cell load if needed."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim"))

from config import get_default_config
from ext_experiment import run_ext_grid
from metrics_ext import SLA_STEPS

OUT = ROOT / "experiments" / "results"
OUT.mkdir(parents=True, exist_ok=True)


def summarise(df):
    rows = []
    for cond, g in df.groupby("condition"):
        tot_e = g.penalty_count_embb.sum()
        tot_v = g.penalty_count_vr.sum()
        tot_q = g.penalty_count_equal.sum()
        tv = tot_e + tot_v + tot_q
        rows.append({
            "condition": cond,
            "viol": float(g.budget_viol_rate.mean()),
            "embb_worse_pooled": float(tot_e / tv) if tv else 0.0,
            "lat_vr": float(g.mean_latency_vr.mean()),
            "lat_embb": float(g.mean_latency_embb.mean()),
            "p95_vr": float(g.p95_latency_vr.mean()),
            "p95_embb": float(g.p95_latency_embb.mean()),
            "sla_vr": float(g.sla_miss_vr.mean()),
            "sla_embb": float(g.sla_miss_embb.mean()),
            "sla_avg": float(g.sla_miss_avg.mean()),
        })
    return rows


def main():
    cfg = get_default_config()
    report = {"sla_steps": SLA_STEPS, "loads": {}}

    for load, scale in (("default", 1.0), ("busy", 1.35)):
        print(f"SLA load={load} scale={scale}", flush=True)
        # Scale offered load and queue clamp together so the busy cell is not an artefact of q_max=100.
        cfg_x = replace(
            cfg,
            a_base={s: v * scale for s, v in cfg.a_base.items()},
            burst_amp=cfg.burst_amp * scale,
            q_max=cfg.q_max * scale,
        )
        df = run_ext_grid(
            cfg_x, ["unshielded", "per_agent", "joint_qp"], n_seeds=100,
            lag_mode="paper", load_scale=1.0,
        )
        df.to_csv(OUT / f"sla_{load}.csv", index=False)
        report["loads"][load] = {"scale": scale, "rows": summarise(df)}
        print(report["loads"][load], flush=True)

    (OUT / "sla_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Wrote", OUT / "sla_summary.json", flush=True)


if __name__ == "__main__":
    main()
