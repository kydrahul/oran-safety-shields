"""Trace investigation for k_ratio=2.0 shield behavior.

Re-runs 10 seeds under per_agent with k_vr=2.0, k_embb=1.0, rho=0.8,
collect_traces=True. Reports both VR and eMBB queue/cap/allocation behavior
during violation windows to distinguish H1 (fraction flips) vs H2 (magnitude
shrinks).

Output: results/k2_trace_debug.csv (new file), console summary.
"""

import numpy as np
import pandas as pd
from dataclasses import replace

from config import get_default_config
from experiment import run_single_episode
from policy import compute_per_agent_caps
from dynamics import service_rate


def main():
    cfg = get_default_config()
    cfg = replace(cfg, k={"vr": 2.0, "embb": 1.0}, rho=0.8)

    T = cfg.T  # 200
    B = cfg.B  # 10.0

    n_seeds = 10
    all_rows = []

    print("=" * 70)
    print(f"k=2.0 TRACE INVESTIGATION ({n_seeds} seeds, T={T}, rho={cfg.rho})")
    print("=" * 70)

    # Also load existing CSV for cross-check
    df_existing = pd.read_csv("results/k_sensitivity_sweep.csv")
    df_existing = df_existing[
        (df_existing["condition"] == "per_agent")
        & (df_existing["rho"] == 0.8)
        & (df_existing["k_vr"] == 2.0)
        & (df_existing["k_embb"] == 1.0)
    ]

    for seed in range(n_seeds):
        rng = np.random.default_rng(seed)
        metrics, traces = run_single_episode(
            cfg, "per_agent", rng, collect_traces=True
        )

        # Cross-check violation count against existing CSV
        expected_viol_rate = df_existing[df_existing["seed"] == seed][
            "budget_viol_rate"
        ].values
        actual_viol_rate = metrics.budget_violations / T
        if len(expected_viol_rate) > 0:
            match = abs(actual_viol_rate - expected_viol_rate[0]) < 1e-6
            xcheck = "MATCH" if match else f"MISMATCH (expected {expected_viol_rate[0]})"
        else:
            xcheck = "no existing data"
        print(f"\n  Seed {seed}: viol_rate={actual_viol_rate:.3f} [{xcheck}]")

        # Identify violation windows
        b_sums = np.array(traces["b_sum"])
        violation_mask = b_sums > B + 1e-9

        n_violations = violation_mask.sum()
        if n_violations == 0:
            print(f"    No violations in this seed, skipping traces.")
            continue

        # Extract traces during violations
        q_vr_viol = np.array(traces["q_vr"])[violation_mask]
        q_embb_viol = np.array(traces["q_embb"])[violation_mask]
        L_vr_viol = np.array(traces["L_vr"])[violation_mask]
        L_embb_viol = np.array(traces["L_embb"])[violation_mask]

        # Reconstruct per-window allocations during violations
        # We need cap and proposed values. We'll recompute from the traces.
        a_vr_all = np.array(traces["a_vr"])
        a_embb_all = np.array(traces["a_embb"])

        viol_indices = np.where(violation_mask)[0]

        for t_idx in viol_indices:
            # Reconstruct the demand history that the shield would have seen
            # at window t_idx. per_agent uses d_prev and d_prev2.
            if t_idx >= 2:
                d_prev_vr = a_vr_all[t_idx - 1]
                d_prev_embb = a_embb_all[t_idx - 1]
                d_prev2_vr = a_vr_all[t_idx - 2]
                d_prev2_embb = a_embb_all[t_idx - 2]
            elif t_idx == 1:
                d_prev_vr = a_vr_all[0]
                d_prev_embb = a_embb_all[0]
                d_prev2_vr = cfg.a_base["vr"]
                d_prev2_embb = cfg.a_base["embb"]
            else:  # t_idx == 0
                d_prev_vr = cfg.a_base["vr"]
                d_prev_embb = cfg.a_base["embb"]
                d_prev2_vr = cfg.a_base["vr"]
                d_prev2_embb = cfg.a_base["embb"]

            d_prev = {"vr": d_prev_vr, "embb": d_prev_embb}
            d_prev2 = {"vr": d_prev2_vr, "embb": d_prev2_embb}

            caps = compute_per_agent_caps(d_prev, d_prev2, cfg.k, B)

            # Greedy proposal: q/k (but we need the pre-step queue)
            # The traces store post-step queues. The pre-step queue at t is
            # approximately the post-step queue at t-1.
            if t_idx > 0:
                q_pre_vr = np.array(traces["q_vr"])[t_idx - 1]
                q_pre_embb = np.array(traces["q_embb"])[t_idx - 1]
            else:
                q_pre_vr = 0.0
                q_pre_embb = 0.0

            b_proposed_vr = min(q_pre_vr / cfg.k["vr"], caps["vr"])
            b_proposed_embb = min(q_pre_embb / cfg.k["embb"], caps["embb"])
            b_sum_proposed = b_proposed_vr + b_proposed_embb

            cap_util_vr = b_proposed_vr / caps["vr"] if caps["vr"] > 1e-9 else 0.0
            cap_util_embb = b_proposed_embb / caps["embb"] if caps["embb"] > 1e-9 else 0.0

            # Scale-down factor
            scale_factor = B / b_sum_proposed if b_sum_proposed > B else 1.0
            b_exec_vr = b_proposed_vr * scale_factor
            b_exec_embb = b_proposed_embb * scale_factor

            # Latency penalty: L(actual) - L(if no scaledown)
            mu_exec_vr = service_rate(b_exec_vr, cfg.k["vr"])
            mu_exec_embb = service_rate(b_exec_embb, cfg.k["embb"])
            mu_ideal_vr = service_rate(b_proposed_vr, cfg.k["vr"])
            mu_ideal_embb = service_rate(b_proposed_embb, cfg.k["embb"])

            def lat(q, mu):
                return q / mu if mu > 1e-9 else 1e6

            L_exec_vr = lat(q_pre_vr, mu_exec_vr)
            L_exec_embb = lat(q_pre_embb, mu_exec_embb)
            L_ideal_vr = lat(q_pre_vr, mu_ideal_vr)
            L_ideal_embb = lat(q_pre_embb, mu_ideal_embb)

            penalty_vr = L_exec_vr - L_ideal_vr
            penalty_embb = L_exec_embb - L_ideal_embb

            row = {
                "seed": seed, "t": t_idx,
                "q_pre_vr": q_pre_vr, "q_pre_embb": q_pre_embb,
                "cap_vr": caps["vr"], "cap_embb": caps["embb"],
                "b_proposed_vr": b_proposed_vr, "b_proposed_embb": b_proposed_embb,
                "b_sum_proposed": b_sum_proposed,
                "cap_util_vr": cap_util_vr, "cap_util_embb": cap_util_embb,
                "scale_factor": scale_factor,
                "b_exec_vr": b_exec_vr, "b_exec_embb": b_exec_embb,
                "penalty_vr": penalty_vr, "penalty_embb": penalty_embb,
                "embb_worse": int(penalty_embb > penalty_vr + 1e-4),
                "vr_worse": int(penalty_vr > penalty_embb + 1e-4),
                "equal": int(abs(penalty_embb - penalty_vr) <= 1e-4),
            }
            all_rows.append(row)

        # Per-seed summary
        seed_df = pd.DataFrame([r for r in all_rows if r["seed"] == seed])
        n = len(seed_df)
        print(f"    Violations: {n}")
        print(f"    VR queue during violations:  mean={seed_df['q_pre_vr'].mean():.3f}, "
              f"frac<=0.5: {(seed_df['q_pre_vr'] <= 0.5).mean():.1%}")
        print(f"    eMBB queue during violations: mean={seed_df['q_pre_embb'].mean():.3f}")
        print(f"    Cap utilization VR:   mean={seed_df['cap_util_vr'].mean():.3f}")
        print(f"    Cap utilization eMBB: mean={seed_df['cap_util_embb'].mean():.3f}")
        print(f"    Scale factor:         mean={seed_df['scale_factor'].mean():.4f}")
        print(f"    eMBB worse: {seed_df['embb_worse'].sum()}/{n} "
              f"({seed_df['embb_worse'].mean():.1%})")
        print(f"    VR worse:   {seed_df['vr_worse'].sum()}/{n} "
              f"({seed_df['vr_worse'].mean():.1%})")
        print(f"    Equal:      {seed_df['equal'].sum()}/{n} "
              f"({seed_df['equal'].mean():.1%})")

    # Global summary
    full_df = pd.DataFrame(all_rows)
    full_df.to_csv("results/k2_trace_debug.csv", index=False)
    print(f"\n  Saved: results/k2_trace_debug.csv ({len(full_df)} violation-window rows)")

    print("\n" + "=" * 70)
    print("GLOBAL SUMMARY (all 10 seeds)")
    print("=" * 70)
    n_total = len(full_df)
    print(f"  Total violation windows: {n_total}")
    print(f"  eMBB worse: {full_df['embb_worse'].sum()}/{n_total} "
          f"({full_df['embb_worse'].mean():.1%})")
    print(f"  VR worse:   {full_df['vr_worse'].sum()}/{n_total} "
          f"({full_df['vr_worse'].mean():.1%})")
    print(f"  Equal:      {full_df['equal'].sum()}/{n_total} "
          f"({full_df['equal'].mean():.1%})")

    print(f"\n  VR queue (during violations):  mean={full_df['q_pre_vr'].mean():.3f}, "
          f"frac<=0.5: {(full_df['q_pre_vr'] <= 0.5).mean():.1%}")
    print(f"  eMBB queue (during violations): mean={full_df['q_pre_embb'].mean():.3f}")
    print(f"  VR cap utilization:   mean={full_df['cap_util_vr'].mean():.3f}")
    print(f"  eMBB cap utilization: mean={full_df['cap_util_embb'].mean():.3f}")
    print(f"  Scale factor:         mean={full_df['scale_factor'].mean():.4f}")
    print(f"  Mean penalty VR:      {full_df['penalty_vr'].mean():.4f}")
    print(f"  Mean penalty eMBB:    {full_df['penalty_embb'].mean():.4f}")
    print(f"  Penalty ratio (eMBB/VR): "
          f"{full_df['penalty_embb'].mean() / max(full_df['penalty_vr'].mean(), 1e-9):.2f}x")

    # H1 vs H2 diagnosis
    print(f"\n  --- Hypothesis Diagnosis ---")
    embb_frac = full_df['embb_worse'].mean()
    if embb_frac < 0.6:
        print(f"  H1 SUPPORTED: fraction near 50/50 ({embb_frac:.1%} eMBB worse)")
        print(f"  => VR's low cap utilization ({full_df['cap_util_vr'].mean():.1%}) "
              f"means proportional scale-down distributes penalty more evenly")
    else:
        print(f"  H2 SUPPORTED: eMBB still worse in {embb_frac:.1%} of violations")
        print(f"  => Direction preserved but magnitude may differ")


if __name__ == "__main__":
    main()
