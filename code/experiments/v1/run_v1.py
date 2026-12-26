"""Run the Version 1 overshoot, counterfactual and inference experiments.

Usage (from anywhere; paths are resolved relative to this file):
    python code/experiments/v1/run_v1.py
    python experiments/v1/run_v1.py          # if cwd is code/

Outputs (all under code/experiments/v1/results/):
    baseline_original_per_seed.csv   original simulator runs at rho=0.8
    per_agent_per_seed.csv           V1 per-seed raw results, all rho values
    per_agent_violations.csv         one row per original violating window
    per_agent_rho_stats.csv          seed-bootstrap summaries per rho
    attribution_stats.csv            tidy category breakdown per rho
    attribution_scenarios.csv        tidy three-scenario rates per rho
    statistical_report.json          full structured statistics/CIs
    environment.json                 hardware/software provenance
    run_metadata.json                configuration and runtime metadata

The original simulator modules and ``experiments/results/`` are not touched.
"""

from __future__ import annotations

import json
import math
import platform
import sys
import time
from dataclasses import replace
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

V1_DIR = Path(__file__).resolve().parent
CODE_DIR = V1_DIR.parents[1]
SIM_DIR = CODE_DIR / "sim"
if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))

from config import SimConfig  # noqa: E402
from experiment import run_experiment  # noqa: E402
from stats import bootstrap_mean_ci, bootstrap_ratio_ci  # noqa: E402
from v1_experiment import run_per_agent_trace_episode  # noqa: E402

RESULTS_DIR = V1_DIR / "results"
FIGURES_DIR = V1_DIR / "figures"
DEFAULT_CONFIG = V1_DIR / "config_v1.json"

CATEGORY_LABELS = {
    "stale_cross_only": "Stale cross-slice only (disappears with current cross)",
    "own_demand_only": "Own-demand residual (persists; residual overshoot >= original)",
    "combined": "Combined (persists; current cross reduces overshoot)",
}


def _load_config(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _json_clean(obj):
    """Recursively convert NaN/inf to None so JSON is standards-compliant."""
    if isinstance(obj, dict):
        return {k: _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def _ci_row(row: dict, prefix: str, ci: dict) -> None:
    row[prefix] = ci["point"]
    row[f"{prefix}_ci_low"] = ci["ci_low"]
    row[f"{prefix}_ci_high"] = ci["ci_high"]


def _environment() -> dict:
    packages = ["numpy", "pandas", "matplotlib", "scipy", "seaborn", "cvxpy"]
    versions = {}
    for pkg in packages:
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = None
    cpu = platform.processor() or platform.machine()
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": cpu,
        "cpu_count": os_cpu_count(),
        "packages": versions,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def os_cpu_count() -> int | None:
    try:
        import os

        return os.cpu_count()
    except Exception:
        return None


def _rho_key(rho: float) -> str:
    return f"{float(rho):.1f}"


def main() -> int:
    t0 = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    data = _load_config(DEFAULT_CONFIG)
    sim_cfg = SimConfig(**data["simulation"])
    n_seeds = int(sim_cfg.n_seeds)
    n_windows = int(sim_cfg.T)
    budget_tol = float(data["budget_tol"])
    delta_ms = float(data["delta_ms"])
    rho_values = [float(r) for r in data["rho_sweep"]]
    baseline_rho = float(data["baseline_rho"])
    boot = data["bootstrap"]
    n_boot = int(boot["n_boot"])
    alpha = float(boot["alpha"])
    boot_seed = int(boot["seed"])

    print("V1 release analysis", flush=True)
    print(f"  config: {DEFAULT_CONFIG}", flush=True)
    print(
        f"  n_seeds={n_seeds}, windows/seed={n_windows}, rho_sweep={rho_values}, "
        f"bootstrap={n_boot} resamples (seed-level, alpha={alpha})",
        flush=True,
    )

    env = _environment()
    (RESULTS_DIR / "environment.json").write_text(
        json.dumps(_json_clean(env), indent=2), encoding="utf-8"
    )

    # ------------------------------------------------------------------
    # 1. Original baseline run (untouched simulator) for comparison/CIs
    # ------------------------------------------------------------------
    baseline_conditions = [(str(c), float(r)) for c, r in data["baseline_conditions"]]
    print("Step 1/4: original baseline simulator runs at rho=0.8...", flush=True)
    baseline_df = run_experiment(sim_cfg, baseline_conditions, n_seeds=n_seeds)
    baseline_df.to_csv(RESULTS_DIR / "baseline_original_per_seed.csv", index=False)
    print(f"  saved baseline_original_per_seed.csv ({len(baseline_df)} rows)", flush=True)

    # ------------------------------------------------------------------
    # 2. V1 paired trajectory: per_agent across rho sweep
    # ------------------------------------------------------------------
    print("Step 2/4: V1 per-agent trace sweep (overshoot + paired counterfactuals)...", flush=True)
    per_seed_rows: list[dict] = []
    violation_rows: list[dict] = []
    total_runs = len(rho_values) * n_seeds
    run_idx = 0
    for rho in rho_values:
        cfg_run = replace(sim_cfg, rho=rho)
        for seed in range(n_seeds):
            out = run_per_agent_trace_episode(cfg_run, seed, budget_tol=budget_tol)
            per_seed_rows.append(out["summary_row"])
            violation_rows.extend(out["violation_rows"])
            run_idx += 1
            if run_idx % max(1, min(10, total_runs)) == 0 or run_idx == total_runs:
                print(
                    f"  [{run_idx}/{total_runs}] per_agent rho={rho} seed={seed} "
                    f"viol={out['summary_row']['n_violations']}",
                    flush=True,
                )

    per_seed_df = pd.DataFrame(per_seed_rows)
    violation_df = pd.DataFrame(violation_rows)
    per_seed_df.to_csv(RESULTS_DIR / "per_agent_per_seed.csv", index=False)
    violation_df.to_csv(RESULTS_DIR / "per_agent_violations.csv", index=False)
    print(
        f"  saved per_agent_per_seed.csv ({len(per_seed_df)} rows) and "
        f"per_agent_violations.csv ({len(violation_df)} violation windows)",
        flush=True,
    )

    # Invariant: all original violating windows must be classified among the
    # three violation-bearing categories, and counts must match per-seed rows.
    for rho in rho_values:
        g = per_seed_df[np.isclose(per_seed_df.rho, rho)]
        assert int(g.n_violations.sum()) == int(g.n_violations_lag2.sum())
        assert int(g.n_violations.sum()) == int(
            (g.n_stale_cross_only + g.n_own_demand_only + g.n_combined).sum()
        )
        assert int(g.n_violations_lag1.sum()) == 0, "lag-1 caps should yield zero violations"
        sub = violation_df[np.isclose(violation_df.rho, rho)]
        assert len(sub) == int(g.n_violations.sum())

    # ------------------------------------------------------------------
    # 3. Seed-level bootstrap summaries
    # ------------------------------------------------------------------
    print("Step 3/4: seed-level bootstrap confidence intervals...", flush=True)
    rho_stats_rows: list[dict] = []
    attribution_rows: list[dict] = []
    scenario_rows: list[dict] = []
    stats_json: dict = {
        "release": data["release"],
        "inference": {
            "unit": "seed",
            "n_seeds": n_seeds,
            "windows_per_seed": n_windows,
            "n_windows_per_rho": n_seeds * n_windows,
            "n_boot": n_boot,
            "alpha": alpha,
            "bootstrap_seed": boot_seed,
            "method": boot["method"],
            "note": "Temporal windows within a seed are not treated as independent; seeds are resampled as clusters.",
        },
        "baseline": {},
        "per_agent_rho": {},
        "attribution": {},
    }

    def mean_ci(values, name):
        return bootstrap_mean_ci(
            values, n_boot=n_boot, alpha=alpha, seed=boot_seed, name=name
        )

    def ratio_ci(num, den, name):
        return bootstrap_ratio_ci(
            num, den, n_boot=n_boot, alpha=alpha, seed=boot_seed, name=name
        )

    # 3a. Baseline CIs from original simulator per-seed table.
    for cond, rho in baseline_conditions:
        if not np.isclose(rho, baseline_rho):
            continue
        g = baseline_df[(baseline_df.condition == cond) & np.isclose(baseline_df.rho, rho)]
        entry = {
            "condition": cond,
            "rho": rho,
            "n_seeds": int(g.seed.nunique()),
            "windows_per_seed": n_windows,
        }
        entry["viol_rate"] = mean_ci(g["budget_viol_rate"].to_numpy(), f"baseline_{cond}_viol_rate")
        entry["mean_latency_vr_steps"] = mean_ci(g["mean_latency_vr"].to_numpy(), "lat_vr")
        entry["mean_latency_embb_steps"] = mean_ci(g["mean_latency_embb"].to_numpy(), "lat_embb")
        entry["mean_latency_vr_ms"] = {
            k: (v * delta_ms if k in ("point", "ci_low", "ci_high", "se") and v is not None else v)
            for k, v in entry["mean_latency_vr_steps"].items()
        }
        entry["mean_latency_embb_ms"] = {
            k: (v * delta_ms if k in ("point", "ci_low", "ci_high", "se") and v is not None else v)
            for k, v in entry["mean_latency_embb_steps"].items()
        }
        entry["mean_delta_l_all_steps"] = mean_ci(g["mean_delta_l_steps"].to_numpy(), "dl_all")
        entry["mean_delta_l_all_ms"] = {
            k: (v * delta_ms if k in ("point", "ci_low", "ci_high", "se") and v is not None else v)
            for k, v in entry["mean_delta_l_all_steps"].items()
        }
        pen_total = (
            g["penalty_count_embb"] + g["penalty_count_vr"] + g["penalty_count_equal"]
        ).to_numpy(dtype=float)
        entry["penalty_count_total"] = float(np.sum(pen_total))
        if np.sum(pen_total) > 0:
            entry["embb_worse_fraction"] = ratio_ci(
                g["penalty_count_embb"].to_numpy(dtype=float),
                pen_total,
                f"baseline_{cond}_embb_worse",
            )
            entry["vr_worse_fraction"] = ratio_ci(
                g["penalty_count_vr"].to_numpy(dtype=float),
                pen_total,
                f"baseline_{cond}_vr_worse",
            )
            entry["tie_fraction"] = ratio_ci(
                g["penalty_count_equal"].to_numpy(dtype=float),
                pen_total,
                f"baseline_{cond}_tie",
            )
        else:
            entry["embb_worse_fraction"] = {
                "point": float("nan"),
                "ci_low": float("nan"),
                "ci_high": float("nan"),
                "defined": False,
                "note": "no violation events / no MAC scaling",
            }
        stats_json["baseline"][cond] = entry

    # 3b. Per-agent rho sweep CIs, overshoot, fairness and attribution.
    for rho in rho_values:
        g = per_seed_df[np.isclose(per_seed_df.rho, rho)].sort_values("seed")
        key = _rho_key(rho)
        row: dict = {
            "rho": rho,
            "n_seeds": int(len(g)),
            "windows_per_seed": n_windows,
            "n_violations_total": int(g["n_violations"].sum()),
            "n_violations_lag1_total": int(g["n_violations_lag1"].sum()),
            "n_violations_current_total": int(g["n_violations_current"].sum()),
            "n_current_only_total": int(g["n_current_only"].sum()),
            "n_persist_current_total": int(g["n_persist_current"].sum()),
            "n_stale_cross_only_total": int(g["n_stale_cross_only"].sum()),
            "n_own_demand_only_total": int(g["n_own_demand_only"].sum()),
            "n_combined_total": int(g["n_combined"].sum()),
        }
        n_viol = g["n_violations"].to_numpy(dtype=float)
        pen_total = (
            g["penalty_count_embb"] + g["penalty_count_vr"] + g["penalty_count_equal"]
        ).to_numpy(dtype=float)
        assert np.all(pen_total == n_viol), "penalty counts must cover every violation"

        # Violation rate and overshoot severity
        c_viol = mean_ci(g["viol_rate_lag2"].to_numpy(), f"viol_rate_{key}")
        _ci_row(row, "viol_rate", c_viol)
        c_abs = ratio_ci(g["sum_abs_overshoot_viol"].to_numpy(), n_viol, f"abs_over_{key}")
        _ci_row(row, "mean_abs_overshoot_viol", c_abs)
        c_norm = ratio_ci(g["sum_norm_overshoot_viol"].to_numpy(), n_viol, f"norm_over_{key}")
        _ci_row(row, "mean_norm_overshoot_viol", c_norm)
        c_f = ratio_ci(
            g["sum_mac_scaling_factor_viol"].to_numpy(), n_viol, f"scaling_{key}"
        )
        _ci_row(row, "mean_mac_scaling_factor_viol", c_f)

        # Incremental MAC-layer latency (steps and ms)
        c_dl_vr_ms = ratio_ci(
            g["sum_delta_L_vr_viol"].to_numpy() * delta_ms, n_viol, f"dl_vr_viol_{key}"
        )
        c_dl_embb_ms = ratio_ci(
            g["sum_delta_L_embb_viol"].to_numpy() * delta_ms, n_viol, f"dl_embb_viol_{key}"
        )
        c_dl_avg_ms = ratio_ci(
            (g["sum_delta_L_vr_viol"].to_numpy() + g["sum_delta_L_embb_viol"].to_numpy())
            * delta_ms,
            2.0 * n_viol,
            f"dl_avg_viol_{key}",
        )
        _ci_row(row, "mean_delta_L_vr_viol_ms", c_dl_vr_ms)
        _ci_row(row, "mean_delta_L_embb_viol_ms", c_dl_embb_ms)
        _ci_row(row, "mean_delta_L_viol_avg_ms", c_dl_avg_ms)
        c_gap_viol_ms = ratio_ci(
            (g["sum_delta_L_embb_viol"].to_numpy() - g["sum_delta_L_vr_viol"].to_numpy())
            * delta_ms,
            n_viol,
            f"dl_gap_viol_{key}",
        )
        _ci_row(row, "mean_delta_L_slice_gap_viol_ms", c_gap_viol_ms)

        # All-window incremental latency (paper Table II definition)
        c_all_vr = mean_ci(
            g["mean_delta_L_vr_all"].to_numpy() * delta_ms, f"dl_vr_all_{key}"
        )
        c_all_embb = mean_ci(
            g["mean_delta_L_embb_all"].to_numpy() * delta_ms, f"dl_embb_all_{key}"
        )
        c_all_avg = mean_ci(
            g["mean_delta_l_steps"].to_numpy() * delta_ms, f"dl_avg_all_{key}"
        )
        _ci_row(row, "mean_delta_L_vr_all_ms", c_all_vr)
        _ci_row(row, "mean_delta_L_embb_all_ms", c_all_embb)
        _ci_row(row, "mean_delta_L_all_avg_ms", c_all_avg)

        # Incremental MAC fairness (event direction)
        c_embb = ratio_ci(
            g["penalty_count_embb"].to_numpy(dtype=float), pen_total, f"embb_frac_{key}"
        )
        c_vr = ratio_ci(
            g["penalty_count_vr"].to_numpy(dtype=float), pen_total, f"vr_frac_{key}"
        )
        c_tie = ratio_ci(
            g["penalty_count_equal"].to_numpy(dtype=float), pen_total, f"tie_frac_{key}"
        )
        _ci_row(row, "embb_worse_fraction", c_embb)
        _ci_row(row, "vr_worse_fraction", c_vr)
        _ci_row(row, "tie_fraction", c_tie)

        # Overall latency (distinct from incremental MAC penalty)
        c_lat_vr = mean_ci(g["mean_latency_vr"].to_numpy(), f"lat_vr_{key}")
        c_lat_embb = mean_ci(g["mean_latency_embb"].to_numpy(), f"lat_embb_{key}")
        c_lat_gap = mean_ci(g["latency_gap_mean_steps"].to_numpy(), f"lat_gap_{key}")
        c_p95_vr = mean_ci(g["p95_latency_vr"].to_numpy(), f"p95_vr_{key}")
        c_p95_embb = mean_ci(g["p95_latency_embb"].to_numpy(), f"p95_embb_{key}")
        _ci_row(row, "mean_latency_vr_steps", c_lat_vr)
        _ci_row(row, "mean_latency_embb_steps", c_lat_embb)
        _ci_row(row, "mean_latency_vr_ms", {**c_lat_vr, "point": c_lat_vr["point"] * delta_ms,
                                             "ci_low": c_lat_vr["ci_low"] * delta_ms,
                                             "ci_high": c_lat_vr["ci_high"] * delta_ms,
                                             "se": c_lat_vr["se"] * delta_ms})
        _ci_row(row, "mean_latency_embb_ms", {**c_lat_embb, "point": c_lat_embb["point"] * delta_ms,
                                              "ci_low": c_lat_embb["ci_low"] * delta_ms,
                                              "ci_high": c_lat_embb["ci_high"] * delta_ms,
                                              "se": c_lat_embb["se"] * delta_ms})
        _ci_row(row, "latency_gap_mean_steps", c_lat_gap)
        _ci_row(row, "mean_p95_latency_vr_steps", c_p95_vr)
        _ci_row(row, "mean_p95_latency_embb_steps", c_p95_embb)
        _ci_row(row, "mean_sla_viol_rate_avg", mean_ci(g["sla_viol_rate_avg"].to_numpy(), f"sla_{key}"))

        # Scenario comparison
        c_lag1 = mean_ci(g["viol_rate_lag1"].to_numpy(), f"viol_lag1_{key}")
        c_current = mean_ci(g["viol_rate_current"].to_numpy(), f"viol_current_{key}")
        c_current_only = mean_ci(g["viol_rate_current_only"].to_numpy(), f"viol_cur_only_{key}")
        _ci_row(row, "viol_rate_lag1", c_lag1)
        _ci_row(row, "viol_rate_current", c_current)
        _ci_row(row, "viol_rate_current_only", c_current_only)
        c_abs_cur = ratio_ci(
            g["sum_abs_overshoot_current_viol"].to_numpy(),
            g["n_violations_current"].to_numpy(dtype=float),
            f"abs_over_cur_{key}",
        )
        _ci_row(row, "mean_abs_overshoot_current_viol", c_abs_cur)

        # Attribution shares among original violations (disjoint partition)
        c_stale = ratio_ci(g["n_stale_cross_only"].to_numpy(dtype=float), n_viol, f"stale_{key}")
        c_own = ratio_ci(g["n_own_demand_only"].to_numpy(dtype=float), n_viol, f"own_{key}")
        c_comb = ratio_ci(g["n_combined"].to_numpy(dtype=float), n_viol, f"combined_{key}")
        c_persist = ratio_ci(g["n_persist_current"].to_numpy(dtype=float), n_viol, f"persist_{key}")
        c_elim = ratio_ci(g["n_eliminated_current"].to_numpy(dtype=float), n_viol, f"elim_{key}")
        _ci_row(row, "stale_cross_share", c_stale)
        _ci_row(row, "own_demand_share", c_own)
        _ci_row(row, "combined_share", c_comb)
        _ci_row(row, "persist_current_share", c_persist)
        _ci_row(row, "eliminated_current_share", c_elim)

        rho_stats_rows.append(row)

        stats_json["per_agent_rho"][key] = {
            "rho": rho,
            "violation": {"rate": c_viol},
            "overshoot": {
                "mean_abs_overshoot_viol": c_abs,
                "mean_norm_overshoot_viol": c_norm,
                "mean_mac_scaling_factor_viol": c_f,
            },
            "incremental_mac_latency": {
                "mean_delta_L_vr_viol_ms": c_dl_vr_ms,
                "mean_delta_L_embb_viol_ms": c_dl_embb_ms,
                "mean_delta_L_viol_avg_ms": c_dl_avg_ms,
                "mean_delta_L_slice_gap_viol_ms": c_gap_viol_ms,
                "mean_delta_L_vr_all_ms": c_all_vr,
                "mean_delta_L_embb_all_ms": c_all_embb,
                "mean_delta_L_all_avg_ms": c_all_avg,
            },
            "incremental_mac_fairness": {
                "embb_worse_fraction": c_embb,
                "vr_worse_fraction": c_vr,
                "tie_fraction": c_tie,
            },
            "overall_latency": {
                "mean_latency_vr_steps": c_lat_vr,
                "mean_latency_embb_steps": c_lat_embb,
                "latency_gap_mean_steps": c_lat_gap,
                "mean_p95_latency_vr_steps": c_p95_vr,
                "mean_p95_latency_embb_steps": c_p95_embb,
                "mean_sla_viol_rate_avg": mean_ci(g["sla_viol_rate_avg"].to_numpy(), f"sla_{key}"),
            },
        }

        # Tidy scenario comparison table
        for scenario, c_obj, col in (
            ("lag2_original", c_viol, "n_violations"),
            ("lag1", c_lag1, "n_violations_lag1"),
            ("current", c_current, "n_violations_current"),
        ):
            scenario_rows.append(
                {
                    "rho": rho,
                    "scenario": scenario,
                    "viol_rate": c_obj["point"],
                    "viol_rate_ci_low": c_obj["ci_low"],
                    "viol_rate_ci_high": c_obj["ci_high"],
                    "n_violations_total": int(g[col].sum()),
                    "n_seeds": int(len(g)),
                    "windows_per_seed": n_windows,
                }
            )

        # Tidy attribution table (shares among original violations)
        attribution_rows.extend(
            [
                {
                    "rho": rho,
                    "category": "stale_cross_only",
                    "label": CATEGORY_LABELS["stale_cross_only"],
                    "n_events": int(g["n_stale_cross_only"].sum()),
                    "share": c_stale["point"],
                    "share_ci_low": c_stale["ci_low"],
                    "share_ci_high": c_stale["ci_high"],
                },
                {
                    "rho": rho,
                    "category": "own_demand_only",
                    "label": CATEGORY_LABELS["own_demand_only"],
                    "n_events": int(g["n_own_demand_only"].sum()),
                    "share": c_own["point"],
                    "share_ci_low": c_own["ci_low"],
                    "share_ci_high": c_own["ci_high"],
                },
                {
                    "rho": rho,
                    "category": "combined",
                    "label": CATEGORY_LABELS["combined"],
                    "n_events": int(g["n_combined"].sum()),
                    "share": c_comb["point"],
                    "share_ci_low": c_comb["ci_low"],
                    "share_ci_high": c_comb["ci_high"],
                },
            ]
        )

        stats_json["attribution"][key] = {
            "rho": rho,
            "scenarios": {
                "lag2_original_viol_rate": c_viol,
                "lag1_viol_rate": c_lag1,
                "current_viol_rate": c_current,
                "current_only_viol_rate": c_current_only,
            },
            "categories": {
                "stale_cross_only": c_stale,
                "own_demand_only": c_own,
                "combined": c_comb,
                "persist_current_share": c_persist,
                "eliminated_current_share": c_elim,
            },
            "category_counts_total": {
                "n_original_violations": int(g["n_violations"].sum()),
                "n_stale_cross_only": int(g["n_stale_cross_only"].sum()),
                "n_own_demand_only": int(g["n_own_demand_only"].sum()),
                "n_combined": int(g["n_combined"].sum()),
                "n_current_only": int(g["n_current_only"].sum()),
                "n_current_violations": int(g["n_violations_current"].sum()),
                "n_lag1_violations": int(g["n_violations_lag1"].sum()),
            },
            "mean_abs_overshoot_current_viol": c_abs_cur,
        }

        print(
            f"  rho={rho:.1f}: viol={c_viol['point']*100:.2f}% "
            f"[{c_viol['ci_low']*100:.2f}, {c_viol['ci_high']*100:.2f}]  "
            f"mean_over={c_abs['point']:.3f} PRB  f={c_f['point']:.3f}  "
            f"stale={c_stale['point']*100:.1f}% own={c_own['point']*100:.1f}% "
            f"combined={c_comb['point']*100:.1f}%",
            flush=True,
        )

    per_agent_rho_stats_df = pd.DataFrame(rho_stats_rows)
    per_agent_rho_stats_df.to_csv(RESULTS_DIR / "per_agent_rho_stats.csv", index=False)
    pd.DataFrame(scenario_rows).to_csv(RESULTS_DIR / "attribution_scenarios.csv", index=False)
    pd.DataFrame(attribution_rows).to_csv(RESULTS_DIR / "attribution_stats.csv", index=False)

    # ------------------------------------------------------------------
    # 4. Save structured statistical report + run metadata
    # ------------------------------------------------------------------
    print("Step 4/4: writing statistical report and metadata...", flush=True)
    # Paper comparison: baseline conditions at rho=0.8 from original simulator.
    paper_targets = {
        "unshielded_rho08_viol": 0.2288,
        "per_agent_rho08_viol": 0.1837,
        "joint_qp_rho08_viol": 0.0,
        "per_agent_rho04_viol": 0.0938,
        "per_agent_rho10_viol": 0.2153,
    }
    paper_check = {}
    for name, target in paper_targets.items():
        if name.startswith("unshielded"):
            cond, rho = "unshielded", 0.8
            got = stats_json["baseline"]["unshielded"]["viol_rate"]["point"]
        elif name.startswith("joint_qp"):
            cond, rho = "joint_qp", 0.8
            got = stats_json["baseline"]["joint_qp"]["viol_rate"]["point"]
        elif name == "per_agent_rho08_viol":
            got = stats_json["per_agent_rho"]["0.8"]["violation"]["rate"]["point"]
        elif name == "per_agent_rho04_viol":
            got = stats_json["per_agent_rho"]["0.4"]["violation"]["rate"]["point"]
        else:
            got = stats_json["per_agent_rho"]["1.0"]["violation"]["rate"]["point"]
        paper_check[name] = {
            "v1_got": got,
            "paper_target_rounded_4dp": target,
            "abs_diff": abs(got - target),
            "within_0.0015": abs(got - target) <= 0.0015,
        }
    # Event-pooled eMBB-worse at rho=0.8 (V1 estimate and original baseline).
    paper_check["per_agent_rho08_embb_worse_pooled"] = {
        "v1_got": stats_json["per_agent_rho"]["0.8"]["incremental_mac_fairness"][
            "embb_worse_fraction"
        ]["point"],
        "original_baseline_got": stats_json["baseline"]["per_agent"]["embb_worse_fraction"][
            "point"
        ],
        "paper_target_rounded_4dp": 0.886,
        "abs_diff": abs(
            stats_json["per_agent_rho"]["0.8"]["incremental_mac_fairness"][
                "embb_worse_fraction"
            ]["point"]
            - 0.886
        ),
        "within_0.01": abs(
            stats_json["per_agent_rho"]["0.8"]["incremental_mac_fairness"][
                "embb_worse_fraction"
            ]["point"]
            - 0.886
        )
        <= 0.01,
    }
    stats_json["paper_comparison"] = paper_check
    stats_json["config"] = data
    (RESULTS_DIR / "statistical_report.json").write_text(
        json.dumps(_json_clean(stats_json), indent=2), encoding="utf-8"
    )

    run_meta = {
        "config_path": str(DEFAULT_CONFIG),
        "runtime_seconds": time.time() - t0,
        "n_baseline_episodes": int(len(baseline_df)),
        "n_v1_episodes": int(len(per_seed_df)),
        "n_violation_rows": int(len(violation_df)),
        "outputs": sorted(p.name for p in RESULTS_DIR.glob("*") if p.is_file()),
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (RESULTS_DIR / "run_metadata.json").write_text(
        json.dumps(_json_clean(run_meta), indent=2), encoding="utf-8"
    )
    print(f"Done in {run_meta['runtime_seconds']:.1f}s", flush=True)
    print(f"Outputs in {RESULTS_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
