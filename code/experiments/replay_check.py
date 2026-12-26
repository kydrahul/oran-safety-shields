"""100-seed replay of the demo engine against the paper headline rates."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim"))

from replay import Episode

OUT = ROOT / "experiments" / "results"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    factored = []
    joint = []
    embb_events = 0
    viol_events = 0
    for seed in range(100):
        ep = Episode(seed=seed, rho=0.8, kappa=1.5, left="per_agent", right="joint_qp")
        snap = ep.run_all()
        factored.append(snap["left"]["viol_rate"])
        joint.append(snap["right"]["viol_rate"])
        for h in ep.left_hist:
            if h["violated"]:
                viol_events += 1
                if h["who_paid"] == "embb":
                    embb_events += 1
        if (seed + 1) % 20 == 0:
            print(f"  {seed+1}/100", flush=True)

    report = {
        "factored_viol": sum(factored) / len(factored),
        "joint_qp_viol": sum(joint) / len(joint),
        "embb_worse_pooled": embb_events / viol_events if viol_events else 0.0,
        "n_viol_events": viol_events,
    }
    print(report, flush=True)
    (OUT / "demo_replay_check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    ok = abs(report["factored_viol"] - 0.1837) <= 0.0015 and report["joint_qp_viol"] == 0.0
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
