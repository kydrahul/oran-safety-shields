"""E1: time-varying cross-slice lag vs paper lag-2 and symmetric lag-1."""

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
        })
    return rows


def main():
    cfg = get_default_config()
    report = {}
    modes = {
        "symmetric": "symmetric",
        "paper_lag2": "paper",
        "uniform_1_2_3": "uniform123",
        "twostate_2_3": "twostate",
    }
    for name, lag_mode in modes.items():
        print(f"lag mode {name}", flush=True)
        df = run_ext_grid(
            cfg, ["unshielded", "per_agent", "joint_qp"], n_seeds=100, lag_mode=lag_mode,
        )
        df.to_csv(OUT / f"lag_{name}.csv", index=False)
        report[name] = summarise(df)
        print(report[name], flush=True)

    (OUT / "lag_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Wrote", OUT / "lag_summary.json", flush=True)


if __name__ == "__main__":
    main()
