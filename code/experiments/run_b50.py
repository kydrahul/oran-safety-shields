"""E3/E4: B=50 integer-PRB cell, synthetic scaled traffic, optional trace envelope."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim"))

from config import get_default_config
from ext_experiment import run_ext_grid

OUT = ROOT / "experiments" / "results"
TRACE = ROOT / "experiments" / "traces" / "downlink_I2650_s.csv"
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
            "sla_avg": float(g.sla_miss_avg.mean()),
        })
    return rows


def scaled_cfg():
    cfg = get_default_config()
    scale = 5.0  # B=10 -> B=50
    return replace(
        cfg,
        B=50.0,
        a_base={s: v * scale for s, v in cfg.a_base.items()},
        burst_amp=cfg.burst_amp * scale,
        q_max=cfg.q_max * scale,
        b_max={s: 50.0 for s in cfg.a_base},
        L_max={"vr": 2.0, "embb": 5.0},
    )


def inspect_trace():
    info = {
        "wintech_twinning": {
            "usable_at_10ms": False,
            "reason": (
                "The WiNTECH commercial-trace twinning set is about 450 GB and logs "
                "PRB counters over 250 ms windows. Mapping those counters onto 10 ms "
                "shield decisions would invent intra-window bursts."
            ),
        },
        "madrid_second_trace": {
            "downloaded": TRACE.exists(),
            "usable_at_10ms": False,
            "reason": (
                "The public Madrid LTE GitLab file is an irregular transport-block "
                "sum series with median gap near 1 s, not per-slice 10 ms PRB demand. "
                "Millisecond raw files are hosted separately and are not slice-labelled."
            ),
        },
    }
    if TRACE.exists():
        df = pd.read_csv(TRACE)
        info["madrid_second_trace"]["columns"] = list(df.columns)
        info["madrid_second_trace"]["rows"] = int(len(df))
        info["madrid_second_trace"]["head"] = df.head(3).to_dict("records")
    return info


def madrid_envelope(T=200, n_seeds=20):
    """Resample Madrid TBS to 1-second bins and treat each second as one window.

    The public GitLab file is irregularly sampled transport-block sums, not
    10 ms slice PRB demand. This run therefore stretches the control interval
    to 1 s and splits cell load 4:3, matching the paper baseline. It is a
    coarse envelope, not a substitute for the paper's 10 ms model.
    """
    df = pd.read_csv(TRACE)
    load_col = "tbs_sum"
    ts = pd.to_datetime(df["timestamp"], unit="s")
    sec = (
        pd.Series(df[load_col].astype(float).to_numpy(), index=ts)
        .resample("1s")
        .sum()
        .fillna(0.0)
    )
    series = sec.to_numpy()
    if len(series) < T:
        raise RuntimeError("trace shorter than episode")

    # Use the busiest contiguous 200-second stretch so the shield is exercised.
    kernel = np.ones(T)
    window_sum = np.convolve(series, kernel, mode="valid")
    start = int(np.argmax(window_sum))
    env = series[start:start + T]
    cfg = scaled_cfg()
    env = env / max(float(env.mean()), 1e-9) * (cfg.a_base["vr"] + cfg.a_base["embb"])
    # Paper load ratio a_VR:a_eMBB = 4:3. A 60/40 bit split at kappa=1.5
    # equalises PRB demand (0.6/1.5 = 0.4/1.0) and forces penalty ties.
    arrivals = {"vr": (4.0 / 7.0) * env, "embb": (3.0 / 7.0) * env}

    rows = []
    from ext_experiment import run_ext_episode
    for cond in ("unshielded", "per_agent", "joint_qp"):
        for seed in range(n_seeds):
            rng = np.random.default_rng(seed)
            summary = run_ext_episode(
                cfg, cond, rng, lag_mode="paper", integer_prb=True,
                external_arrivals=arrivals,
            )
            rows.append({"condition": cond, "seed": seed, **summary})
    return pd.DataFrame(rows), load_col, start


def main():
    report = {"trace_audit": inspect_trace()}
    cfg = scaled_cfg()
    print("B=50 synthetic integer-PRB grid", flush=True)
    df = run_ext_grid(
        cfg, ["unshielded", "per_agent", "joint_qp"], n_seeds=100,
        lag_mode="paper", integer_prb=True,
    )
    df.to_csv(OUT / "b50_synthetic.csv", index=False)
    report["b50_synthetic"] = summarise(df)
    print(report["b50_synthetic"], flush=True)

    if TRACE.exists():
        print("Madrid 1-second envelope (coarse, not 10 ms truth)", flush=True)
        env_df, load_col, start = madrid_envelope(n_seeds=1)
        env_df.to_csv(OUT / "b50_madrid_envelope.csv", index=False)
        report["madrid_envelope"] = {
            "load_col": load_col,
            "start_second": start,
            "note": (
                "1-second resampled cell TBS, busiest 200 s stretch, split 4:3 "
                "into VR/eMBB to match the paper load ratio, control interval "
                "stretched to 1 s. Not a slice-labelled 10 ms trace."
            ),
            "rows": summarise(env_df),
        }
        print(report["madrid_envelope"], flush=True)
    else:
        report["madrid_envelope"] = {
            "ran": False,
            "reason": "Madrid CSV was not available locally.",
        }

    (OUT / "b50_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Wrote", OUT / "b50_summary.json", flush=True)


if __name__ == "__main__":
    main()
