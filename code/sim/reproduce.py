"""Reproduce the paper headline numbers from the vendored simulator.

Usage (from the workspace root):
    cd code
    python -m sim.reproduce
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import get_default_config
from experiment import run_experiment

OUT = ROOT.parent / "experiments" / "results"
OUT.mkdir(parents=True, exist_ok=True)

# Paper targets after the V2 fair-comparison fix (100 seeds, T=200, B=10, kappa=1.5).
TARGETS = {
    "unshielded_rho08_viol": 0.2288,
    "per_agent_rho08_viol": 0.1837,
    "joint_qp_rho08_viol": 0.0,
    "per_agent_rho04_viol": 0.0938,
    "per_agent_rho10_viol": 0.2153,
}


def _mean_viol(df: pd.DataFrame, condition: str, rho: float) -> float:
    sub = df[(df.condition == condition) & (np.isclose(df.rho, rho))]
    return float(sub.budget_viol_rate.mean())


def main() -> int:
    cfg = get_default_config()
    print("Reproducing paper headline grid (100 seeds)...", flush=True)

    main_df = run_experiment(
        cfg,
        [
            ("unshielded", 0.8),
            ("per_agent", 0.8),
            ("joint_qp", 0.8),
            ("per_agent", 0.4),
            ("per_agent", 1.0),
        ],
        n_seeds=100,
    )
    main_df.to_csv(OUT / "reproduce_headline.csv", index=False)

    # Event-pooled eMBB-worse fraction at kappa=1.5, rho=0.8.
    tot_e = int(main_df.loc[main_df.condition == "per_agent", "penalty_count_embb"].sum())
    # The main grid includes per_agent at rho 0.4, 0.8 and 1.0; pool only rho=0.8.
    pa = main_df[(main_df.condition == "per_agent") & (np.isclose(main_df.rho, 0.8))]
    tot_e = int(pa.penalty_count_embb.sum())
    tot_v = int(pa.penalty_count_vr.sum())
    tot_q = int(pa.penalty_count_equal.sum())
    pooled = tot_e / (tot_e + tot_v + tot_q) if (tot_e + tot_v + tot_q) else 0.0

    got = {
        "unshielded_rho08_viol": round(_mean_viol(main_df, "unshielded", 0.8), 4),
        "per_agent_rho08_viol": round(_mean_viol(main_df, "per_agent", 0.8), 4),
        "joint_qp_rho08_viol": round(_mean_viol(main_df, "joint_qp", 0.8), 4),
        "per_agent_rho04_viol": round(_mean_viol(main_df, "per_agent", 0.4), 4),
        "per_agent_rho10_viol": round(_mean_viol(main_df, "per_agent", 1.0), 4),
        "per_agent_rho08_embb_worse_pooled": round(pooled, 4),
    }

    checks = {}
    ok = True
    for key, target in TARGETS.items():
        delta = abs(got[key] - target)
        passed = delta <= 0.0015  # 0.15 percentage-point tolerance
        checks[key] = {"got": got[key], "target": target, "ok": passed}
        ok = ok and passed
        flag = "OK" if passed else "MISMATCH"
        print(f"  {flag:8} {key}: got {got[key]:.4f}  target {target:.4f}", flush=True)

    embb_ok = abs(pooled - 0.886) <= 0.01
    checks["per_agent_rho08_embb_worse_pooled"] = {
        "got": round(pooled, 4),
        "target": 0.886,
        "ok": embb_ok,
    }
    ok = ok and embb_ok
    print(
        f"  {'OK' if embb_ok else 'MISMATCH':8} embb-worse pooled: "
        f"got {pooled:.4f}  target 0.8860",
        flush=True,
    )

    report = {"ok": ok, "got": got, "checks": checks}
    (OUT / "reproduce_headline.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Saved", OUT / "reproduce_headline.json", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
