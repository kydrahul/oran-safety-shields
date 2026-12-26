"""V1 analysis runner for the factored (per-agent) O-RAN safety shield.

This module is additive.  It mirrors ``experiment.run_single_episode`` for
the ``per_agent`` condition exactly, while also collecting:

* per-window overshoot severity records for every violating window;
* paired counterfactual cap scenarios (current cross-slice demand and
  lag-1 cross-slice demand) on the same baseline trajectory;
* per-seed fairness, latency and attribution summaries for seed-level
  bootstrap inference.

The original simulator modules are not modified, so the conference baseline
and ``sim.reproduce`` remain unchanged.
"""

from __future__ import annotations

import numpy as np

from config import SimConfig
from counterfactual import CATEGORIES, cap_scenarios, classify_original_violation
from demand import make_arrival_sequence
from dynamics import latency, service_rate, step_queue
from metrics import RunMetrics
from overshoot import (
    BUDGET_TOL,
    DELTA_MS,
    violation_metrics,
    worse_penalised_slice,
)
from shields import per_agent_shield


def _safe_ratio(numerator: float, denominator: float) -> float:
    return float(numerator) / float(denominator) if denominator else float("nan")


def run_per_agent_trace_episode(
    cfg: SimConfig,
    seed: int,
    *,
    budget_tol: float = BUDGET_TOL,
) -> dict:
    """Run one ``per_agent`` episode and return summary + violation records.

    The baseline path (traffic generation, caps, greedy proposals, MAC
    scaling, queue update and ``RunMetrics.record_step`` call) is identical to
    ``experiment.run_single_episode(cfg, "per_agent", rng)``.  Counterfactual
    calculations reuse the same ``queues`` state at each window and do not
    alter the baseline trajectory.
    """
    slices = list(cfg.a_base.keys())
    if slices != ["vr", "embb"]:
        raise ValueError(f"V1 base analysis expects slices ['vr', 'embb'], got {slices}")

    rng = np.random.default_rng(seed)
    arrivals = make_arrival_sequence(
        T=cfg.T,
        a_base=cfg.a_base,
        burst_prob=cfg.burst_prob,
        burst_amp=cfg.burst_amp,
        rho=cfg.rho,
        rng=rng,
    )

    queues = {s: 0.0 for s in slices}
    d_prev = dict(cfg.a_base)
    d_prev2 = dict(cfg.a_base)
    metrics = RunMetrics(slice_keys=slices, B=cfg.B)
    lat_series = {s: [] for s in slices}
    violation_rows: list[dict] = []

    n_viol_lag2 = 0
    n_viol_lag1 = 0
    n_viol_current = 0
    n_current_only = 0
    n_persist_current = 0
    n_eliminated_current = 0
    category_counts = {cat: 0 for cat in CATEGORIES}

    sum_overshoot_lag2 = 0.0
    sum_norm_overshoot_lag2 = 0.0
    sum_scaling_lag2 = 0.0
    sum_overshoot_current_all = 0.0
    sum_overshoot_current_on_persist = 0.0
    sum_overshoot_lag1_all = 0.0
    sum_delta_l_viol = {s: 0.0 for s in slices}
    sum_delta_l_all = {s: 0.0 for s in slices}

    for t in range(cfg.T):
        d_curr = {s: arrivals[s][t] for s in slices}

        # --- Baseline factored shield (paper lag-2 cross estimate) ---
        caps_by_scenario = cap_scenarios(d_prev, d_prev2, d_curr, cfg.k, cfg.B)
        caps_c = caps_by_scenario["lag2_original"]
        caps_b = caps_by_scenario["lag1"]
        caps_a = caps_by_scenario["current"]

        # Every scenario receives the same greedy q_s / k_s proposal before
        # its local cap, and reads the same queue state at window t.
        b_c, info_c = per_agent_shield(queues, cfg.k, caps_c)
        b_b, _ = per_agent_shield(queues, cfg.k, caps_b)
        b_a, _ = per_agent_shield(queues, cfg.k, caps_a)

        vm_c = violation_metrics(b_c, cfg.B, budget_tol=budget_tol)
        vm_b = violation_metrics(b_b, cfg.B, budget_tol=budget_tol)
        vm_a = violation_metrics(b_a, cfg.B, budget_tol=budget_tol)

        # --- Ideal latencies before MAC scale-down (baseline definition) ---
        mu_ideal = {s: service_rate(b_c[s], cfg.k[s]) for s in slices}
        l_ideal = {s: latency(queues[s], mu_ideal[s]) for s in slices}

        # --- Physical constraint enforcement (exact baseline branch) ---
        if vm_c["allocated_prbs"] <= cfg.B + budget_tol:
            b_exec = dict(b_c)
            scaling = 1.0
        else:
            scaling = cfg.B / vm_c["allocated_prbs"]
            b_exec = {s: b_c[s] * scaling for s in slices}

        mu = {s: service_rate(b_exec[s], cfg.k[s]) for s in slices}
        L = {s: latency(queues[s], mu[s]) for s in slices}
        delta_l = {s: L[s] - l_ideal[s] for s in slices}

        # Exact baseline metrics call (unchanged semantics).
        metrics.exec_sum += sum(b_exec.values())
        metrics.record_step(
            t=t,
            b=b_c,
            q=queues,
            L=L,
            mu=mu,
            L_max=cfg.L_max,
            B=cfg.B,
            shield_info=info_c,
            L_ideal=l_ideal,
        )

        for s in slices:
            sum_delta_l_all[s] += delta_l[s]

        # --- Paired counterfactual bookkeeping (baseline path untouched) ---
        if vm_a["violation"]:
            n_viol_current += 1
            sum_overshoot_current_all += vm_a["abs_overshoot"]
            if not vm_c["violation"]:
                n_current_only += 1
        if vm_b["violation"]:
            n_viol_lag1 += 1
            sum_overshoot_lag1_all += vm_b["abs_overshoot"]

        if vm_c["violation"]:
            n_viol_lag2 += 1
            sum_overshoot_lag2 += vm_c["abs_overshoot"]
            sum_norm_overshoot_lag2 += vm_c["norm_overshoot"]
            sum_scaling_lag2 += vm_c["mac_scaling_factor"]
            for s in slices:
                sum_delta_l_viol[s] += delta_l[s]

            category = classify_original_violation(
                vm_c["abs_overshoot"],
                vm_b["abs_overshoot"],
                vm_a["abs_overshoot"],
                budget_tol=budget_tol,
            )
            category_counts[category] += 1

            if vm_a["violation"]:
                n_persist_current += 1
                sum_overshoot_current_on_persist += vm_a["abs_overshoot"]
            else:
                n_eliminated_current += 1

            worse = worse_penalised_slice(delta_l)
            violation_rows.append(
                {
                    "condition": "per_agent",
                    "rho": float(cfg.rho),
                    "seed": int(seed),
                    "window": int(t),
                    "B": float(cfg.B),
                    "b_vr": float(b_c["vr"]),
                    "b_embb": float(b_c["embb"]),
                    "allocated_prbs": float(vm_c["allocated_prbs"]),
                    "abs_overshoot": float(vm_c["abs_overshoot"]),
                    "norm_overshoot": float(vm_c["norm_overshoot"]),
                    "mac_scaling_factor": float(vm_c["mac_scaling_factor"]),
                    "delta_L_vr_steps": float(delta_l["vr"]),
                    "delta_L_embb_steps": float(delta_l["embb"]),
                    "delta_L_vr_ms": float(delta_l["vr"] * DELTA_MS),
                    "delta_L_embb_ms": float(delta_l["embb"] * DELTA_MS),
                    "delta_L_avg_steps": float(0.5 * (delta_l["vr"] + delta_l["embb"])),
                    "worse_slice": worse,
                    "q_vr": float(queues["vr"]),
                    "q_embb": float(queues["embb"]),
                    "L_vr_steps": float(L["vr"]),
                    "L_embb_steps": float(L["embb"]),
                    "L_ideal_vr_steps": float(l_ideal["vr"]),
                    "L_ideal_embb_steps": float(l_ideal["embb"]),
                    "d_vr_t": float(d_curr["vr"]),
                    "d_embb_t": float(d_curr["embb"]),
                    "d_vr_t_1": float(d_prev["vr"]),
                    "d_embb_t_1": float(d_prev["embb"]),
                    "d_vr_t_2": float(d_prev2["vr"]),
                    "d_embb_t_2": float(d_prev2["embb"]),
                    "allocated_current_cross": float(vm_a["allocated_prbs"]),
                    "abs_overshoot_current_cross": float(vm_a["abs_overshoot"]),
                    "violation_current_cross": bool(vm_a["violation"]),
                    "allocated_lag1_cross": float(vm_b["allocated_prbs"]),
                    "abs_overshoot_lag1_cross": float(vm_b["abs_overshoot"]),
                    "violation_lag1_cross": bool(vm_b["violation"]),
                    "attribution_category": category,
                    "stale_cross_overshoot_increment": float(
                        vm_c["abs_overshoot"] - vm_a["abs_overshoot"]
                    ),
                }
            )

        # --- Queue update and demand history shift (exact baseline) ---
        for s in slices:
            lat_series[s].append(L[s])
            queues[s] = step_queue(queues[s], arrivals[s][t], mu[s], cfg.q_max)

        d_prev2 = dict(d_prev)
        d_prev = {s: arrivals[s][t] for s in slices}

    summary = metrics.summary()
    n_windows = int(cfg.T)
    n_viol = int(metrics.budget_violations)
    if n_viol != n_viol_lag2:
        raise AssertionError("Violation count mismatch between RunMetrics and V1 trace")

    P95 = {s: float(np.percentile(lat_series[s], 95)) for s in slices}
    mean_dl_viol = {s: _safe_ratio(sum_delta_l_viol[s], n_viol) for s in slices}
    mean_dl_all = {s: sum_delta_l_all[s] / n_windows for s in slices}

    row = {
        "condition": "per_agent",
        "rho": float(cfg.rho),
        "seed": int(seed),
        "n_windows": n_windows,
        **summary,
        "n_violations": n_viol,
        "p95_latency_vr": P95["vr"],
        "p95_latency_embb": P95["embb"],
        "latency_gap_mean_steps": float(summary["mean_latency_embb"] - summary["mean_latency_vr"]),
        "sum_abs_overshoot_viol": float(sum_overshoot_lag2),
        "mean_abs_overshoot_viol": _safe_ratio(sum_overshoot_lag2, n_viol),
        "mean_norm_overshoot_viol": _safe_ratio(sum_norm_overshoot_lag2, n_viol),
        "mean_mac_scaling_factor_viol": _safe_ratio(sum_scaling_lag2, n_viol),
        "sum_norm_overshoot_viol": float(sum_norm_overshoot_lag2),
        "sum_mac_scaling_factor_viol": float(sum_scaling_lag2),
        "sum_delta_L_vr_viol": float(sum_delta_l_viol["vr"]),
        "sum_delta_L_embb_viol": float(sum_delta_l_viol["embb"]),
        "mean_delta_L_vr_viol": mean_dl_viol["vr"],
        "mean_delta_L_embb_viol": mean_dl_viol["embb"],
        "mean_delta_L_vr_viol_ms": float(mean_dl_viol["vr"] * DELTA_MS),
        "mean_delta_L_embb_viol_ms": float(mean_dl_viol["embb"] * DELTA_MS),
        "mean_delta_L_viol_avg_steps": _safe_ratio(
            sum_delta_l_viol["vr"] + sum_delta_l_viol["embb"], 2.0 * n_viol
        ),
        "delta_L_slice_gap_viol_steps": float(mean_dl_viol["embb"] - mean_dl_viol["vr"]),
        "mean_delta_L_vr_all": mean_dl_all["vr"],
        "mean_delta_L_embb_all": mean_dl_all["embb"],
        "mean_delta_L_vr_all_ms": float(mean_dl_all["vr"] * DELTA_MS),
        "mean_delta_L_embb_all_ms": float(mean_dl_all["embb"] * DELTA_MS),
        "mean_delta_L_all_avg_steps": float(
            0.5 * (sum_delta_l_all["vr"] + sum_delta_l_all["embb"]) / n_windows
        ),
        "n_violations_lag2": n_viol_lag2,
        "n_violations_lag1": n_viol_lag1,
        "n_violations_current": n_viol_current,
        "viol_rate_lag2": n_viol_lag2 / n_windows,
        "viol_rate_lag1": n_viol_lag1 / n_windows,
        "viol_rate_current": n_viol_current / n_windows,
        "n_current_only": n_current_only,
        "viol_rate_current_only": n_current_only / n_windows,
        "n_persist_current": n_persist_current,
        "n_eliminated_current": n_eliminated_current,
        "n_stale_cross_only": category_counts["stale_cross_only"],
        "n_own_demand_only": category_counts["own_demand_only"],
        "n_combined": category_counts["combined"],
        "n_no_violation": category_counts["no_violation"],
        "sum_abs_overshoot_current_viol": float(sum_overshoot_current_all),
        "sum_abs_overshoot_current_on_persist": float(sum_overshoot_current_on_persist),
        "sum_abs_overshoot_lag1_viol": float(sum_overshoot_lag1_all),
    }
    return {"summary_row": row, "violation_rows": violation_rows}
