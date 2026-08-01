"""Phase 6 sanity checks for experiment.py.

Checks performed:
1. Run 3 seeds x 1 condition, print DataFrame shape and contents
2. Seed reproducibility: same seed -> identical metrics
3. Different seeds -> different metrics
4. Full 6-condition grid (3 shields x 2 traffic modes) x 3 seeds
5. Confirm expected pattern across conditions
"""

import numpy as np
import pandas as pd
from config import get_default_config
from experiment import run_single_episode, run_experiment
from dataclasses import replace


def main():
    cfg = get_default_config()

    print("=" * 70)
    print("PHASE 6 SANITY CHECKS")
    print("=" * 70)

    # --- Check 1: 3 seeds x 1 condition ----------------------------------
    print("\n-- CHECK 1: 3 seeds x 1 condition (per_agent, rho=0.8) --\n")
    conditions = [("per_agent", 0.8)]
    df = run_experiment(cfg, conditions, n_seeds=3)
    print(f"\n  DataFrame shape: {df.shape}  (expect (3, 14))")
    print(f"  Columns: {list(df.columns)}")
    print()
    print(df.to_string(index=False))
    assert df.shape[0] == 3, f"FAIL: expected 3 rows, got {df.shape[0]}"
    assert "budget_viol_rate" in df.columns
    assert "condition" in df.columns
    print("\n  PASS")

    # --- Check 2: Seed reproducibility ------------------------------------
    print("\n-- CHECK 2: Seed reproducibility --\n")
    cfg_08 = replace(cfg, rho=0.8)

    rng_a = np.random.default_rng(42)
    m_a = run_single_episode(cfg_08, "per_agent", rng_a)
    s_a = m_a.summary()

    rng_b = np.random.default_rng(42)  # same seed
    m_b = run_single_episode(cfg_08, "per_agent", rng_b)
    s_b = m_b.summary()

    all_match = True
    for key in s_a:
        if abs(s_a[key] - s_b[key]) > 1e-12:
            print(f"  MISMATCH: {key}: {s_a[key]} vs {s_b[key]}")
            all_match = False
    if all_match:
        print("  Same seed -> identical metrics. PASS")
    else:
        print("  FAIL: seed reproducibility broken")
        assert False

    # --- Check 3: Different seeds -> different metrics --------------------
    print("\n-- CHECK 3: Different seeds -> different metrics --\n")
    rng_c = np.random.default_rng(99)  # different seed
    m_c = run_single_episode(cfg_08, "per_agent", rng_c)
    s_c = m_c.summary()

    any_differ = False
    for key in s_a:
        if abs(s_a[key] - s_c[key]) > 1e-12:
            any_differ = True
            break
    if any_differ:
        print("  Different seeds -> different metrics. PASS")
    else:
        print("  WARNING: different seeds produced identical metrics!")

    # --- Check 4: Full 6-condition grid -----------------------------------
    print("\n-- CHECK 4: Full grid (3 shields x 2 traffic modes x 3 seeds) --\n")
    conditions = [
        ("no_shield", 0.0),
        ("no_shield", 0.8),
        ("per_agent", 0.0),
        ("per_agent", 0.8),
        ("joint_qp", 0.0),
        ("joint_qp", 0.8),
    ]
    df = run_experiment(cfg, conditions, n_seeds=3)
    print(f"\n  DataFrame shape: {df.shape}  (expect (18, 14))")
    assert df.shape[0] == 18, f"FAIL: expected 18 rows, got {df.shape[0]}"

    # --- Check 5: Expected pattern ----------------------------------------
    print("\n-- CHECK 5: Expected pattern across conditions --\n")

    # Aggregate: mean across seeds
    agg = df.groupby(["condition", "rho"]).agg({
        "budget_viol_rate": "mean",
        "sla_viol_rate_avg": "mean",
        "total_service": "mean",
        "mean_latency_vr": "mean",
        "mean_latency_embb": "mean",
        "shield_intervention_rate": "mean",
    }).reset_index()

    print(agg.to_string(index=False))

    # Verify: no_shield and joint_qp never violate budget
    ns = agg[agg["condition"] == "no_shield"]
    jq = agg[agg["condition"] == "joint_qp"]
    pa = agg[agg["condition"] == "per_agent"]

    assert (ns["budget_viol_rate"] == 0).all(), \
        "FAIL: no_shield should have 0 budget violations"
    print("\n  no_shield: budget_viol_rate = 0 for all rho  PASS")

    assert (jq["budget_viol_rate"] == 0).all(), \
        "FAIL: joint_qp should have 0 budget violations"
    print("  joint_qp: budget_viol_rate = 0 for all rho  PASS")

    # per_agent with rho=0.8 should have higher violation rate than rho=0.0
    pa_corr = pa[pa["rho"] == 0.8]["budget_viol_rate"].values[0]
    pa_uncorr = pa[pa["rho"] == 0.0]["budget_viol_rate"].values[0]
    print(f"  per_agent: budget_viol_rate(rho=0.8) = {pa_corr:.4f}, "
          f"budget_viol_rate(rho=0.0) = {pa_uncorr:.4f}")
    if pa_corr > pa_uncorr:
        print("  Correlated > Uncorrelated  PASS")
    else:
        print("  WARNING: correlated did NOT exceed uncorrelated "
              "(may happen with few seeds)")

    # per_agent should have nonzero budget violations at rho=0.8
    assert pa_corr > 0, "FAIL: per_agent should have budget violations at rho=0.8"
    print("  per_agent: budget_viol_rate(rho=0.8) > 0  PASS")

    print("\n" + "=" * 70)
    print("PHASE 6 SANITY CHECKS COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
