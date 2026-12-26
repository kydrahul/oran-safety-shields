"""Validate the V1 release outputs against the original simulator and invariants.

Usage:
    python code/experiments/v1/validate_v1.py

Checks performed:
1. Required CSVs/JSONs/figures exist and are well-formed.
2. Original baseline reproduction (sim.reproduce outputs) still passes.
3. V1 per-agent trajectory and summaries match the untouched simulator exactly
   for all 100 seeds at rho = 0.4, 0.8 and 1.0 (and window trace for seeds 0/1).
4. Counterfactual scenarios are recomputed from the stored per-window queue,
   demand history and greedy proposal state; paired conditions match.
5. Statistical points match raw seed-level aggregations; selected bootstrap
   intervals are recomputed from scratch with the documented configuration.
6. Plots and CSV schemas/row counts satisfy the V1 deliverables.

Writes ``results/validation_report.json`` and exits non-zero on any failure.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

V1_DIR = Path(__file__).resolve().parent
CODE_DIR = V1_DIR.parents[1]
SIM_DIR = CODE_DIR / "sim"
if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))

from config import SimConfig  # noqa: E402
from counterfactual import CATEGORIES, cap_scenarios  # noqa: E402
from experiment import run_single_episode  # noqa: E402
from overshoot import allocation_sum  # noqa: E402
from shields import per_agent_shield  # noqa: E402
from stats import bootstrap_mean_ci, bootstrap_ratio_ci  # noqa: E402

RESULTS_DIR = V1_DIR / "results"
FIGURES_DIR = V1_DIR / "figures"
ORIG_RESULTS = CODE_DIR / "experiments" / "results"

EXPECTED_FIGURES = [
    "fig_baseline_rates_ci.png",
    "fig_overshoot_abs_hist.png",
    "fig_overshoot_norm_hist.png",
    "fig_mac_scaling_factor_dist.png",
    "fig_incremental_latency_dist.png",
    "fig_overshoot_summary_by_rho.png",
    "fig_overshoot_distributions_by_rho.png",
    "fig_counterfactual_scenario_rates.png",
    "fig_attribution_breakdown.png",
    "fig_stale_information_contribution.png",
]

COMMON_SUMMARY_COLUMNS = [
    "budget_viol_rate",
    "sla_viol_rate_avg",
    "total_service",
    "shield_intervention_rate",
    "qp_infeasibility_rate",
    "mean_delta_l_steps",
    "mean_delta_l_viol_steps",
    "resource_utilization",
    "resource_wastage",
    "penalty_count_equal",
    "penalty_fraction_equal",
    "penalty_count_vr",
    "penalty_fraction_vr",
    "penalty_count_embb",
    "penalty_fraction_embb",
    "vr_penalty_fraction",
    "embb_penalty_fraction",
    "sla_viol_rate_vr",
    "total_service_vr",
    "mean_latency_vr",
    "sla_viol_rate_embb",
    "total_service_embb",
    "mean_latency_embb",
]

REQUIRED_VIOLATION_COLUMNS = [
    "condition",
    "rho",
    "seed",
    "window",
    "B",
    "allocated_prbs",
    "abs_overshoot",
    "norm_overshoot",
    "mac_scaling_factor",
    "delta_L_vr_steps",
    "delta_L_embb_steps",
    "delta_L_vr_ms",
    "delta_L_embb_ms",
    "d_vr_t",
    "d_embb_t",
    "d_vr_t_1",
    "d_embb_t_1",
    "d_vr_t_2",
    "d_embb_t_2",
    "q_vr",
    "q_embb",
    "allocated_current_cross",
    "allocated_lag1_cross",
    "violation_current_cross",
    "violation_lag1_cross",
    "attribution_category",
    "stale_cross_overshoot_increment",
]


class Validator:
    def __init__(self) -> None:
        self.checks: list[dict] = []

    def check(self, name: str, passed: bool, detail) -> None:
        self.checks.append({"name": name, "passed": bool(passed), "detail": detail})
        flag = "PASS" if passed else "FAIL"
        print(f"  [{flag}] {name}: {detail}", flush=True)

    def to_dict(self) -> dict:
        n = len(self.checks)
        n_pass = sum(1 for c in self.checks if c["passed"])
        return {
            "ok": n_pass == n,
            "n_checks": n,
            "n_passed": n_pass,
            "checks": self.checks,
        }


def _max_abs_diff(merged: pd.DataFrame, cols: list[str]) -> float:
    max_diff = 0.0
    for col in cols:
        a = merged[f"{col}_left"].to_numpy(dtype=float)
        b = merged[f"{col}_right"].to_numpy(dtype=float)
        if len(a):
            max_diff = max(max_diff, float(np.max(np.abs(a - b))))
    return max_diff


def main() -> int:
    v = Validator()
    print("Validating V1 release outputs...", flush=True)

    # ------------------------------------------------------------------
    # 1. Required files
    # ------------------------------------------------------------------
    required_result_files = [
        "baseline_original_per_seed.csv",
        "per_agent_per_seed.csv",
        "per_agent_violations.csv",
        "per_agent_rho_stats.csv",
        "attribution_stats.csv",
        "attribution_scenarios.csv",
        "statistical_report.json",
        "environment.json",
        "run_metadata.json",
    ]
    missing = [f for f in required_result_files if not (RESULTS_DIR / f).is_file()]
    config_path = V1_DIR / "config_v1.json"
    v.check(
        "required_result_files",
        len(missing) == 0 and config_path.is_file(),
        {"missing": missing, "config_exists": config_path.is_file()},
    )
    if missing or not config_path.is_file():
        report = v.to_dict()
        (RESULTS_DIR / "validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return 1

    config = json.loads(config_path.read_text(encoding="utf-8"))
    sim_cfg = SimConfig(**config["simulation"])
    n_seeds = int(sim_cfg.n_seeds)
    T = int(sim_cfg.T)
    B = float(sim_cfg.B)
    tol = float(config["budget_tol"])
    rho_values = [float(r) for r in config["rho_sweep"]]
    boot = config["bootstrap"]
    n_boot, alpha, boot_seed = int(boot["n_boot"]), float(boot["alpha"]), int(boot["seed"])

    per_seed = pd.read_csv(RESULTS_DIR / "per_agent_per_seed.csv")
    viol = pd.read_csv(RESULTS_DIR / "per_agent_violations.csv")
    rho_stats = pd.read_csv(RESULTS_DIR / "per_agent_rho_stats.csv").sort_values("rho")
    attr = pd.read_csv(RESULTS_DIR / "attribution_stats.csv")
    scen = pd.read_csv(RESULTS_DIR / "attribution_scenarios.csv")
    baseline_orig = pd.read_csv(RESULTS_DIR / "baseline_original_per_seed.csv")
    stats = json.loads((RESULTS_DIR / "statistical_report.json").read_text(encoding="utf-8"))
    metadata = json.loads((RESULTS_DIR / "run_metadata.json").read_text(encoding="utf-8"))
    env = json.loads((RESULTS_DIR / "environment.json").read_text(encoding="utf-8"))

    v.check(
        "config_locked_baseline",
        n_seeds == 100
        and T == 200
        and abs(B - 10.0) < 1e-12
        and rho_values == [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        and n_boot == 10000
        and abs(alpha - 0.05) < 1e-12,
        {"n_seeds": n_seeds, "T": T, "B": B, "rho_values": rho_values,
         "n_boot": n_boot, "alpha": alpha, "bootstrap_seed": boot_seed},
    )
    v.check(
        "environment_recorded",
        bool(env.get("python")) and "numpy" in env.get("packages", {}) and env["packages"].get("numpy") is not None,
        {"python": env.get("python", "").split()[0], "platform": env.get("platform"),
         "cpu_count": env.get("cpu_count"), "packages": env.get("packages")},
    )

    # ------------------------------------------------------------------
    # 2. Original baseline reproduction still passes
    # ------------------------------------------------------------------
    repro_json_path = ORIG_RESULTS / "reproduce_headline.json"
    repro_csv_path = ORIG_RESULTS / "reproduce_headline.csv"
    repro_json = json.loads(repro_json_path.read_text(encoding="utf-8")) if repro_json_path.is_file() else None
    v.check(
        "original_baseline_reproduction_json",
        bool(repro_json and repro_json.get("ok") is True),
        {"path": str(repro_json_path), "ok": repro_json.get("ok") if repro_json else None},
    )
    repro_csv = pd.read_csv(repro_csv_path) if repro_csv_path.is_file() else None
    if repro_csv is not None:
        merged_base = baseline_orig.merge(
            repro_csv, on=["condition", "rho", "seed"], suffixes=("_left", "_right"), how="inner"
        )
        max_diff_base = _max_abs_diff(merged_base, COMMON_SUMMARY_COLUMNS)
        v.check(
            "baseline_run_matches_paper_reproduction",
            len(merged_base) == len(baseline_orig) == 300 and max_diff_base <= 1e-12,
            {"matched_rows": int(len(merged_base)), "max_abs_diff": max_diff_base},
        )
    else:
        v.check("baseline_run_matches_paper_reproduction", False, "reproduce_headline.csv missing")

    # ------------------------------------------------------------------
    # 3. New V1 metrics do not change original per-agent behaviour
    # ------------------------------------------------------------------
    if repro_csv is not None:
        repro_pa = repro_csv[repro_csv.condition == "per_agent"].copy()
        v1_pa = per_seed[per_seed.rho.isin([0.4, 0.8, 1.0])].copy()
        merged = v1_pa.merge(
            repro_pa, on=["condition", "rho", "seed"], suffixes=("_left", "_right"), how="inner"
        )
        max_diff = _max_abs_diff(merged, COMMON_SUMMARY_COLUMNS)
        v.check(
            "v1_per_agent_matches_original_simulator_all_seeds",
            len(merged) == 300 and max_diff <= 1e-12,
            {"matched_rows": int(len(merged)), "rhos": [0.4, 0.8, 1.0],
             "n_seeds_per_rho": 100, "max_abs_diff": max_diff},
        )
    else:
        v.check("v1_per_agent_matches_original_simulator_all_seeds", False, "reproduce_headline.csv missing")

    # Trace-level window check for seeds 0 and 1 at rho=0.8.
    trace_ok = True
    trace_detail = {}
    for seed in (0, 1):
        rng = np.random.default_rng(seed)
        _, trace = run_single_episode(sim_cfg, "per_agent", rng, collect_traces=True)
        b_sums = np.asarray(trace["b_sum"], dtype=float)
        windows_orig = np.where(b_sums > B + tol)[0].tolist()
        rows = viol[(np.isclose(viol.rho, 0.8)) & (viol.seed == seed)].sort_values("window")
        windows_v1 = rows["window"].astype(int).tolist()
        vals_match = False
        if len(rows) == len(windows_orig):
            vals_match = bool(
                np.allclose(rows["allocated_prbs"].to_numpy(), b_sums[windows_orig], atol=1e-12, rtol=0)
            )
        ok = windows_orig == windows_v1 and vals_match
        trace_ok = trace_ok and ok
        trace_detail[f"seed_{seed}"] = {
            "n_violations": len(windows_orig), "windows_equal": windows_orig == windows_v1,
            "b_sum_equal": vals_match,
        }
    v.check("v1_violation_trace_matches_original_windows", trace_ok, trace_detail)

    # Internal metric identities.
    ident_cols_1 = np.abs(per_seed["mean_delta_l_steps"] - per_seed["mean_delta_L_all_avg_steps"])
    ident_cols_2 = np.abs(per_seed["mean_delta_l_viol_steps"] - per_seed["mean_delta_L_viol_avg_steps"])
    pen_total = per_seed["penalty_count_vr"] + per_seed["penalty_count_embb"] + per_seed["penalty_count_equal"]
    v.check(
        "new_metrics_do_not_change_original_derived_quantities",
        float(ident_cols_1.max()) <= 1e-12
        and float(ident_cols_2.max()) <= 1e-12
        and bool((pen_total == per_seed["n_violations"]).all())
        and float(np.abs(per_seed["mean_delta_L_vr_all_ms"] / 10.0 - per_seed["mean_delta_L_vr_all"]).max()) <= 1e-12,
        {"max_diff_delta_l_all": float(ident_cols_1.max()),
         "max_diff_delta_l_viol": float(ident_cols_2.max()),
         "penalty_counts_cover_all_violations": bool((pen_total == per_seed["n_violations"]).all())},
    )

    # ------------------------------------------------------------------
    # 4. Paired counterfactual checks + violation-record definitions
    # ------------------------------------------------------------------
    required_missing = [c for c in REQUIRED_VIOLATION_COLUMNS if c not in viol.columns]
    v.check(
        "violation_csv_required_columns",
        len(required_missing) == 0 and len(viol) > 0,
        {"missing_columns": required_missing, "rows": int(len(viol))},
    )
    key_cols = REQUIRED_VIOLATION_COLUMNS
    null_counts = {c: int(viol[c].isna().sum()) for c in key_cols if c in viol.columns}
    bad_nulls = {c: n for c, n in null_counts.items() if n}
    v.check("violation_csv_no_missing_values", len(bad_nulls) == 0, {"null_counts_nonzero": bad_nulls})

    # Check row-level formulas on the whole violation CSV.
    abs_over = viol["allocated_prbs"] - viol["B"]
    norm_over = abs_over / viol["B"]
    f_expected = viol["B"] / viol["allocated_prbs"]
    row_formula_max = float(
        max(
            np.max(np.abs(viol["abs_overshoot"] - abs_over)),
            np.max(np.abs(viol["norm_overshoot"] - norm_over)),
            np.max(np.abs(viol["mac_scaling_factor"] - f_expected)),
            np.max(np.abs(viol["L_vr_steps"] - viol["L_ideal_vr_steps"] - viol["delta_L_vr_steps"])),
            np.max(np.abs(viol["L_embb_steps"] - viol["L_ideal_embb_steps"] - viol["delta_L_embb_steps"])),
            np.max(np.abs(viol["delta_L_vr_ms"] - 10.0 * viol["delta_L_vr_steps"])),
            np.max(np.abs(viol["delta_L_embb_ms"] - 10.0 * viol["delta_L_embb_steps"])),
        )
    )
    v.check(
        "violation_metric_definitions_hold_all_rows",
        row_formula_max <= 1e-9
        and bool((viol["abs_overshoot"] > tol).all())
        and bool((viol["mac_scaling_factor"] < 1.0).all())
        and bool((viol["norm_overshoot"] > 0.0).all())
        and bool((viol["delta_L_vr_steps"] >= -1e-12).all())
        and bool((viol["delta_L_embb_steps"] >= -1e-12).all())
        and bool(viol["violation_lag1_cross"].eq(False).all()),
        {"max_abs_formula_error": row_formula_max, "n_rows": int(len(viol))},
    )

    # Recompute all three paired scenarios for every original violating row
    # from stored q(t), own/cross demand history, and greedy q/k proposals.
    max_pair_err = 0.0
    max_lag1_alloc = 0.0
    n_bad_category = 0
    for row in viol.itertuples(index=False):
        queues = {"vr": float(row.q_vr), "embb": float(row.q_embb)}
        d_prev = {"vr": float(row.d_vr_t_1), "embb": float(row.d_embb_t_1)}
        d_prev2 = {"vr": float(row.d_vr_t_2), "embb": float(row.d_embb_t_2)}
        d_curr = {"vr": float(row.d_vr_t), "embb": float(row.d_embb_t)}
        caps = cap_scenarios(d_prev, d_prev2, d_curr, sim_cfg.k, B)
        b_c, _ = per_agent_shield(queues, sim_cfg.k, caps["lag2_original"])
        b_b, _ = per_agent_shield(queues, sim_cfg.k, caps["lag1"])
        b_a, _ = per_agent_shield(queues, sim_cfg.k, caps["current"])
        s_c, s_b, s_a = allocation_sum(b_c), allocation_sum(b_b), allocation_sum(b_a)
        max_pair_err = max(
            max_pair_err,
            abs(s_c - float(row.allocated_prbs)),
            abs(s_b - float(row.allocated_lag1_cross)),
            abs(s_a - float(row.allocated_current_cross)),
        )
        max_lag1_alloc = max(max_lag1_alloc, s_b)
        o_c = max(s_c - B, 0.0) if s_c > B + tol else 0.0
        o_a = max(s_a - B, 0.0) if s_a > B + tol else 0.0
        if o_c <= tol:
            expected = "no_violation"
        elif o_a <= tol:
            expected = "stale_cross_only"
        elif o_a >= o_c - tol:
            expected = "own_demand_only"
        else:
            expected = "combined"
        if expected != row.attribution_category:
            n_bad_category += 1
    v.check(
        "counterfactual_pairing_recomputed_all_violation_rows",
        max_pair_err <= 1e-9 and max_lag1_alloc <= B + tol and n_bad_category == 0
        and bool(set(viol["attribution_category"].unique()).issubset(set(CATEGORIES) - {"no_violation"})),
        {"rows_recomputed": int(len(viol)), "max_allocation_error": max_pair_err,
         "max_lag1_allocation": max_lag1_alloc, "category_mismatches": n_bad_category},
    )

    # Category counts must partition every seed's original violations and match CSV.
    cat_sum = per_seed["n_stale_cross_only"] + per_seed["n_own_demand_only"] + per_seed["n_combined"]
    cat_counts_csv = viol.groupby(["rho", "seed"]).size().reset_index(name="n_rows")
    merged_cat = per_seed.merge(cat_counts_csv, on=["rho", "seed"], suffixes=("", "_csv"), how="left")
    merged_cat["n_rows"] = merged_cat["n_rows"].fillna(0).astype(int)
    v.check(
        "attribution_categories_partition_violations",
        bool((cat_sum == per_seed["n_violations"]).all())
        and bool((merged_cat["n_violations"] == merged_cat["n_rows"]).all())
        and bool((per_seed["n_eliminated_current"] == per_seed["n_stale_cross_only"]).all())
        and bool((per_seed["n_persist_current"] == per_seed["n_own_demand_only"] + per_seed["n_combined"]).all()),
        {"original_violations": int(per_seed["n_violations"].sum()),
         "stale_cross_only": int(per_seed["n_stale_cross_only"].sum()),
         "own_demand_only": int(per_seed["n_own_demand_only"].sum()),
         "combined": int(per_seed["n_combined"].sum()),
         "csv_rows": int(len(viol))},
    )
    v.check(
        "scenario_lag1_zero_and_counts_consistent",
        bool((per_seed["n_violations_lag1"] == 0).all())
        and bool((per_seed["n_eliminated_current"] + per_seed["n_persist_current"] == per_seed["n_violations"]).all())
        and bool((per_seed["n_violations_current"] == per_seed["n_persist_current"] + per_seed["n_current_only"]).all()),
        {"total_lag1_violations": int(per_seed["n_violations_lag1"].sum()),
         "total_current_violations": int(per_seed["n_violations_current"].sum()),
         "total_current_only": int(per_seed["n_current_only"].sum())},
    )

    # ------------------------------------------------------------------
    # 5. Statistical calculations
    # ------------------------------------------------------------------
    points_ok = True
    point_detail = {}
    for rho in rho_values:
        g = per_seed[np.isclose(per_seed.rho, rho)].sort_values("seed")
        row = rho_stats[np.isclose(rho_stats.rho, rho)].iloc[0]
        n = g["n_violations"].to_numpy(dtype=float)
        checks = {
            "viol_rate": float(g["viol_rate_lag2"].mean()),
            "mean_abs_overshoot_viol": float(g["sum_abs_overshoot_viol"].sum() / n.sum()),
            "mean_norm_overshoot_viol": float(g["sum_norm_overshoot_viol"].sum() / n.sum()),
            "mean_mac_scaling_factor_viol": float(g["sum_mac_scaling_factor_viol"].sum() / n.sum()),
            "mean_delta_L_vr_viol_ms": float(10.0 * g["sum_delta_L_vr_viol"].sum() / n.sum()),
            "mean_delta_L_embb_viol_ms": float(10.0 * g["sum_delta_L_embb_viol"].sum() / n.sum()),
            "embb_worse_fraction": float(g["penalty_count_embb"].sum() / n.sum()),
            "stale_cross_share": float(g["n_stale_cross_only"].sum() / n.sum()),
            "own_demand_share": float(g["n_own_demand_only"].sum() / n.sum()),
            "combined_share": float(g["n_combined"].sum() / n.sum()),
            "viol_rate_lag1": float(g["viol_rate_lag1"].mean()),
            "viol_rate_current": float(g["viol_rate_current"].mean()),
            "mean_latency_vr_steps": float(g["mean_latency_vr"].mean()),
            "mean_latency_embb_steps": float(g["mean_latency_embb"].mean()),
        }
        errs = {k: abs(float(row[k]) - val) for k, val in checks.items()}
        max_err = max(errs.values())
        share_sum = float(row["stale_cross_share"] + row["own_demand_share"] + row["combined_share"])
        if max_err > 1e-10 or abs(share_sum - 1.0) > 1e-10:
            points_ok = False
        point_detail[f"rho_{rho:.1f}"] = {
            "max_abs_point_error": max_err,
            "share_sum": share_sum,
            "n_seeds": int(len(g)),
            "windows_per_seed": int(T),
        }
    v.check("statistical_points_match_raw_seed_aggregates", points_ok, point_detail)

    # CI ordering and bounds for all reported columns.
    ci_bad = []
    for col in rho_stats.columns:
        if not col.endswith("_ci_low"):
            continue
        base_col = col[: -len("_ci_low")]
        hi_col = f"{base_col}_ci_high"
        if hi_col not in rho_stats.columns:
            continue
        lo = rho_stats[col].to_numpy(dtype=float)
        pt = rho_stats[base_col].to_numpy(dtype=float)
        hi = rho_stats[hi_col].to_numpy(dtype=float)
        if not np.all(np.isfinite(lo) & np.isfinite(pt) & np.isfinite(hi)):
            ci_bad.append((base_col, "non-finite"))
        elif not np.all(lo <= hi + 1e-12):
            ci_bad.append((base_col, "low>high"))
        elif not np.all((lo <= pt + 1e-9) & (pt <= hi + 1e-9)):
            ci_bad.append((base_col, "point outside CI"))
        if any(tok in base_col for tok in ("fraction", "share", "viol_rate")):
            if not np.all((lo >= -1e-12) & (hi <= 1.0 + 1e-12)):
                ci_bad.append((base_col, "fraction outside [0,1]"))
        if any(tok in base_col for tok in ("overshoot", "scaling", "delta_L", "latency")):
            if not np.all(lo >= -1e-9):
                ci_bad.append((base_col, "negative lower bound"))
    v.check(
        "bootstrap_intervals_valid_bounds_and_ordering",
        len(ci_bad) == 0,
        {"n_interval_columns": sum(1 for c in rho_stats.columns if c.endswith("_ci_low")),
         "violations": ci_bad},
    )

    # Recompute selected bootstrap CIs from raw data with the documented seed.
    recompute_ok = True
    recompute_detail = {}
    for rho in rho_values:
        g = per_seed[np.isclose(per_seed.rho, rho)].sort_values("seed")
        row = rho_stats[np.isclose(rho_stats.rho, rho)].iloc[0]
        n = g["n_violations"].to_numpy(dtype=float)
        ts = 0.0
        c1 = bootstrap_mean_ci(g["viol_rate_lag2"].to_numpy(), n_boot=n_boot, alpha=alpha, seed=boot_seed)
        c2 = bootstrap_ratio_ci(g["sum_abs_overshoot_viol"].to_numpy(), n, n_boot=n_boot, alpha=alpha, seed=boot_seed)
        pen = (g["penalty_count_embb"] + g["penalty_count_vr"] + g["penalty_count_equal"]).to_numpy(dtype=float)
        c3 = bootstrap_ratio_ci(g["penalty_count_embb"].to_numpy(dtype=float), pen, n_boot=n_boot, alpha=alpha, seed=boot_seed)
        for ci, col in ((c1, "viol_rate"), (c2, "mean_abs_overshoot_viol"), (c3, "embb_worse_fraction")):
            ts = max(
                ts,
                abs(ci["point"] - row[col]),
                abs(ci["ci_low"] - row[f"{col}_ci_low"]),
                abs(ci["ci_high"] - row[f"{col}_ci_high"]),
            )
        if ts > 1e-10:
            recompute_ok = False
        recompute_detail[f"rho_{rho:.1f}"] = {"max_abs_diff": ts, "n_boot": n_boot,
                                               "bootstrap_seed": boot_seed}
    v.check("bootstrap_intervals_recomputed_from_raw", recompute_ok, recompute_detail)

    # Deterministic bootstrap: repeat one calculation and compare.
    g08 = per_seed[np.isclose(per_seed.rho, 0.8)].sort_values("seed")
    d1 = bootstrap_mean_ci(g08["viol_rate_lag2"].to_numpy(), n_boot=n_boot, alpha=alpha, seed=boot_seed)
    d2 = bootstrap_mean_ci(g08["viol_rate_lag2"].to_numpy(), n_boot=n_boot, alpha=alpha, seed=boot_seed)
    v.check(
        "bootstrap_deterministic_with_fixed_seed",
        abs(d1["ci_low"] - d2["ci_low"]) < 1e-15 and abs(d1["ci_high"] - d2["ci_high"]) < 1e-15,
        {"ci_low": d1["ci_low"], "ci_high": d1["ci_high"]},
    )

    # JSON/CSV consistency for key reported values.
    json_csv_ok = True
    for rho in rho_values:
        key = f"{rho:.1f}"
        row = rho_stats[np.isclose(rho_stats.rho, rho)].iloc[0]
        for jval, csv_col in [
            ("violation.rate", "viol_rate"),
            ("overshoot.mean_abs_overshoot_viol", "mean_abs_overshoot_viol"),
            ("incremental_mac_fairness.embb_worse_fraction", "embb_worse_fraction"),
        ]:
            node = stats["per_agent_rho"][key]
            for part in jval.split("."):
                node = node[part]
            if abs(node["point"] - row[csv_col]) > 1e-12:
                json_csv_ok = False
        # Tidy tables consistency
        attr_rows = attr[np.isclose(attr.rho, rho)]
        scen_rows = scen[np.isclose(scen.rho, rho)]
        if len(attr_rows) != 3 or len(scen_rows) != 3:
            json_csv_ok = False
        if abs(attr_rows["share"].sum() - 1.0) > 1e-10:
            json_csv_ok = False
        for sc_name, col in (("lag2_original", "viol_rate"), ("lag1", "viol_rate_lag1"),
                             ("current", "viol_rate_current")):
            srow = scen_rows[scen_rows.scenario == sc_name].iloc[0]
            if abs(srow["viol_rate"] - row[col]) > 1e-12:
                json_csv_ok = False
    v.check(
        "json_and_tidy_csv_consistency",
        json_csv_ok,
        {"per_agent_rho_keys": sorted(stats["per_agent_rho"].keys()),
         "attribution_rows": int(len(attr)), "scenario_rows": int(len(scen))},
    )

    # ------------------------------------------------------------------
    # 6. CSV structure, plots, pipeline metadata
    # ------------------------------------------------------------------
    v.check(
        "per_seed_csv_structure",
        len(per_seed) == len(rho_values) * n_seeds
        and per_seed.duplicated(["rho", "seed"]).sum() == 0
        and sorted(per_seed.rho.unique().tolist()) == rho_values
        and bool((per_seed.groupby("rho")["seed"].nunique() == n_seeds).all())
        and bool((per_seed["n_windows"] == T).all()),
        {"rows": int(len(per_seed)), "rhos": sorted(per_seed.rho.unique().tolist()),
         "seeds_per_rho": int(n_seeds), "n_windows": T},
    )
    v.check(
        "violation_csv_uniqueness_and_row_count",
        int(len(viol)) == int(per_seed["n_violations"].sum())
        and viol.duplicated(["rho", "seed", "window"]).sum() == 0
        and bool(viol["window"].between(0, T - 1).all())
        and bool(viol["seed"].between(0, n_seeds - 1).all())
        and bool(viol["rho"].isin(rho_values).all())
        and bool((viol["B"] == B).all()),
        {"violation_rows": int(len(viol)),
         "sum_per_seed_violations": int(per_seed["n_violations"].sum()),
         "duplicates": int(viol.duplicated(["rho", "seed", "window"]).sum())},
    )
    v.check(
        "baseline_csv_structure",
        len(baseline_orig) == 300
        and baseline_orig.duplicated(["condition", "rho", "seed"]).sum() == 0,
        {"rows": int(len(baseline_orig)),
         "conditions": sorted(baseline_orig.condition.unique().tolist())},
    )
    v.check(
        "metadata_outputs_consistent",
        metadata.get("n_violation_rows") == int(len(viol))
        and metadata.get("n_v1_episodes") == int(len(per_seed))
        and metadata.get("n_baseline_episodes") == int(len(baseline_orig)),
        {"runtime_seconds": metadata.get("runtime_seconds"),
         "n_v1_episodes": metadata.get("n_v1_episodes"),
         "n_baseline_episodes": metadata.get("n_baseline_episodes"),
         "n_violation_rows": metadata.get("n_violation_rows")},
    )

    fig_bad = []
    fig_detail = {}
    for name in EXPECTED_FIGURES:
        path = FIGURES_DIR / name
        if not path.is_file():
            fig_bad.append((name, "missing"))
            continue
        size = path.stat().st_size
        try:
            img = mpimg.imread(path)
            h, w = int(img.shape[0]), int(img.shape[1])
            ok = size > 5000 and h >= 300 and w >= 300
        except Exception as exc:  # pragma: no cover
            fig_bad.append((name, f"unreadable: {exc}"))
            continue
        fig_detail[name] = {"bytes": size, "width": w, "height": h}
        if not ok:
            fig_bad.append((name, f"too small/bad shape: {size} bytes, {w}x{h}"))
    v.check(
        "all_required_figures_exist_and_readable",
        len(fig_bad) == 0 and len(fig_detail) == len(EXPECTED_FIGURES),
        {"n_figures": len(fig_detail), "problems": fig_bad},
    )

    # Paper comparison checks recorded by run_v1.
    paper_checks = stats.get("paper_comparison", {})
    paper_ok = True
    for key, chk in paper_checks.items():
        tol_key = "within_0.0015" if "within_0.0015" in chk else "within_0.01"
        if not chk.get(tol_key, False):
            paper_ok = False
    v.check("v1_headline_matches_paper_targets", paper_ok and len(paper_checks) == 6, paper_checks)

    report = v.to_dict()
    report["validated_utc"] = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    (RESULTS_DIR / "validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"\nValidation: {report['n_passed']}/{report['n_checks']} checks passed",
        flush=True,
    )
    print(f"Wrote {RESULTS_DIR / 'validation_report.json'}", flush=True)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
