"""Phase 4 sanity checks for shields.py.

Checks performed:
1. no_shield: pass-through verification
2. per_agent_shield: basic greedy proposals
3. per_agent_shield + correlated bursts: verify budget violations occur
4. per_agent_shield + uncorrelated: verify violations are rare
5. per_agent_shield: each agent respects its local cap
6. joint_qp_shield: over-budget projection
7. joint_qp_shield: under-budget pass-through
8. joint_qp_shield: large over-budget redistribution
9. joint_qp_shield: infeasibility detection
"""

import numpy as np
from config import get_default_config
from demand import make_arrival_sequence
from policy import compute_per_agent_caps
from dynamics import service_rate, step_queue
from shields import no_shield, per_agent_shield, joint_qp_shield


def main():
    cfg = get_default_config()
    B = cfg.B

    print("=" * 70)
    print("PHASE 4 SANITY CHECKS")
    print("=" * 70)

    # --- Check 1: no_shield pass-through ----------------------------------
    print("\n-- CHECK 1: no_shield pass-through --\n")
    b_in = {"vr": 6.0, "embb": 4.0}
    b_out, info = no_shield(b_in)
    print(f"  input:  {b_in}")
    print(f"  output: {b_out}")
    print(f"  info:   {info}")
    assert b_out == b_in, f"FAIL: output != input"
    assert info["intervened"] is False
    print("  PASS")

    # --- Check 2: per_agent_shield basic ----------------------------------
    print("\n-- CHECK 2: per_agent_shield basic proposals --\n")

    # Case A: queues are moderate, caps are generous -> request = q/k
    queues = {"vr": 6.0, "embb": 4.0}
    caps = {"vr": 8.0, "embb": 8.0}
    b, info = per_agent_shield(queues, cfg.k, caps)
    print(f"  queues={queues}, caps={caps}")
    print(f"  proposals: vr={b['vr']:.4f} (q/k={6.0/1.5:.4f}), "
          f"embb={b['embb']:.4f} (q/k={4.0/1.0:.4f})")
    assert abs(b["vr"] - 4.0) < 1e-9  # 6/1.5 = 4
    assert abs(b["embb"] - 4.0) < 1e-9  # 4/1.0 = 4
    print("  PASS")

    # Case B: queues are large, caps are tight -> request = cap
    queues = {"vr": 30.0, "embb": 20.0}
    caps = {"vr": 5.0, "embb": 5.0}
    b, info = per_agent_shield(queues, cfg.k, caps)
    print(f"  queues={queues}, caps={caps}")
    print(f"  proposals: vr={b['vr']:.4f} (capped at {caps['vr']}), "
          f"embb={b['embb']:.4f} (capped at {caps['embb']})")
    assert abs(b["vr"] - 5.0) < 1e-9  # capped
    assert abs(b["embb"] - 5.0) < 1e-9  # capped
    print("  PASS")

    # --- Check 3: per_agent_shield + correlated bursts -> violations ------
    print("\n-- CHECK 3: per_agent_shield with correlated bursts (rho=0.8) --\n")
    print("  Running full simulation loop (T=200) to count budget violations\n")

    violations_corr = _run_per_agent_sim(cfg, rho=0.8, seed=42)

    # --- Check 4: per_agent_shield + uncorrelated -> few violations -------
    print("\n-- CHECK 4: per_agent_shield with uncorrelated bursts (rho=0.0) --\n")
    print("  Running full simulation loop (T=200) to count budget violations\n")

    violations_uncorr = _run_per_agent_sim(cfg, rho=0.0, seed=42)

    print("\n  Comparison:")
    print(f"    Correlated (rho=0.8):   {violations_corr['n_violations']}/{violations_corr['n_windows']} "
          f"({violations_corr['rate']:.1%}) windows over budget")
    print(f"    Uncorrelated (rho=0.0): {violations_uncorr['n_violations']}/{violations_uncorr['n_windows']} "
          f"({violations_uncorr['rate']:.1%}) windows over budget")
    if violations_corr["rate"] > violations_uncorr["rate"]:
        print("  PASS -- correlated bursts cause MORE budget violations")
    else:
        print("  WARNING -- correlated bursts did NOT cause more violations!")

    # --- Check 5: Local cap always respected ------------------------------
    print("\n-- CHECK 5: Each agent always respects its local cap --\n")
    print(f"  Correlated: all proposals <= cap? {violations_corr['all_local_ok']}")
    print(f"  Uncorrelated: all proposals <= cap? {violations_uncorr['all_local_ok']}")
    assert violations_corr["all_local_ok"], "FAIL: local cap violated (correlated)"
    assert violations_uncorr["all_local_ok"], "FAIL: local cap violated (uncorrelated)"
    print("  PASS")

    # --- Check 6: joint_qp_shield -- over-budget projection ---------------
    print("\n-- CHECK 6: joint_qp_shield -- over-budget projection --\n")
    b_proposed = {"vr": 7.0, "embb": 5.0}  # sum = 12 > B=10
    b_min = {"vr": 0.0, "embb": 0.0}
    b_max = {"vr": 10.0, "embb": 10.0}
    b_opt, info = joint_qp_shield(b_proposed, B, b_min, b_max)
    opt_sum = sum(b_opt.values())
    print(f"  proposed: {b_proposed} (sum={sum(b_proposed.values()):.1f})")
    print(f"  optimal:  vr={b_opt['vr']:.4f}, embb={b_opt['embb']:.4f} (sum={opt_sum:.4f})")
    print(f"  info: {info}")
    assert opt_sum <= B + 1e-6, f"FAIL: sum={opt_sum} > B={B}"
    assert info["intervened"] is True
    assert info["infeasible"] is False
    # The QP should keep relative ratio close: both reduced by ~1 each
    print(f"  PASS (sum <= B, intervened={info['intervened']})")

    # --- Check 7: joint_qp_shield -- under-budget pass-through ------------
    print("\n-- CHECK 7: joint_qp_shield -- under-budget (no intervention) --\n")
    b_proposed = {"vr": 3.0, "embb": 4.0}  # sum = 7 < B=10
    b_opt, info = joint_qp_shield(b_proposed, B, b_min, b_max)
    print(f"  proposed: {b_proposed} (sum={sum(b_proposed.values()):.1f})")
    print(f"  optimal:  vr={b_opt['vr']:.4f}, embb={b_opt['embb']:.4f}")
    print(f"  info: {info}")
    assert info["intervened"] is False, f"FAIL: should not intervene"
    assert info["infeasible"] is False
    # Values should match input closely
    assert abs(b_opt["vr"] - 3.0) < 1e-3
    assert abs(b_opt["embb"] - 4.0) < 1e-3
    print("  PASS (no intervention needed)")

    # --- Check 8: joint_qp_shield -- large over-budget --------------------
    print("\n-- CHECK 8: joint_qp_shield -- large over-budget --\n")
    b_proposed = {"vr": 11.0, "embb": 11.0}  # sum = 22 >> B=10
    b_opt, info = joint_qp_shield(b_proposed, B, b_min, b_max)
    opt_sum = sum(b_opt.values())
    print(f"  proposed: {b_proposed} (sum={sum(b_proposed.values()):.1f})")
    print(f"  optimal:  vr={b_opt['vr']:.4f}, embb={b_opt['embb']:.4f} (sum={opt_sum:.4f})")
    assert opt_sum <= B + 1e-6, f"FAIL: sum={opt_sum}"
    assert info["intervened"] is True
    # With equal proposals and equal bounds, should split ~equally
    assert abs(b_opt["vr"] - 5.0) < 0.5, f"FAIL: expected ~5.0, got {b_opt['vr']}"
    print("  PASS")

    # --- Check 9: joint_qp_shield -- infeasibility ------------------------
    print("\n-- CHECK 9: joint_qp_shield -- infeasibility detection --\n")
    b_proposed = {"vr": 7.0, "embb": 5.0}
    b_min_infeasible = {"vr": 6.0, "embb": 6.0}  # sum(b_min) = 12 > B = 10
    b_opt, info = joint_qp_shield(b_proposed, B, b_min_infeasible, b_max)
    print(f"  b_min = {b_min_infeasible} (sum={sum(b_min_infeasible.values())} > B={B})")
    print(f"  info: {info}")
    print(f"  fallback allocation: {b_opt}")
    assert info["infeasible"] is True, f"FAIL: should be infeasible"
    assert abs(b_opt["vr"] - 5.0) < 1e-9, "FAIL: fallback should be B/2"
    assert abs(b_opt["embb"] - 5.0) < 1e-9, "FAIL: fallback should be B/2"
    print("  PASS (infeasible detected, fallback to equal split)")

    print("\n" + "=" * 70)
    print("PHASE 4 SANITY CHECKS COMPLETE")
    print("=" * 70)


def _run_per_agent_sim(cfg, rho, seed):
    """Run a full per-agent simulation and track budget violations.

    Returns a dict with stats and prints a detailed table of violating windows.
    """
    T = cfg.T
    B = cfg.B
    rng = np.random.default_rng(seed)

    arrivals = make_arrival_sequence(
        T=T, a_base=cfg.a_base, burst_prob=cfg.burst_prob,
        burst_amp=cfg.burst_amp, rho=rho, rng=rng,
    )

    queues = {"vr": 0.0, "embb": 0.0}
    # Demand history: t-1 and t-2 (initialize with baseline)
    d_prev = dict(cfg.a_base)   # t-1
    d_prev2 = dict(cfg.a_base)  # t-2

    n_violations = 0
    all_local_ok = True
    violation_rows = []

    for t in range(T):
        # Compute per-agent caps from stale cross-estimates
        caps = compute_per_agent_caps(d_prev, d_prev2, B)

        # Independent greedy proposals
        b, info = per_agent_shield(queues, cfg.k, caps)
        b_sum = sum(b.values())

        # Check local cap compliance
        for s in b:
            if b[s] > caps[s] + 1e-9:
                all_local_ok = False

        # Check budget violation
        violated = b_sum > B + 1e-9
        if violated:
            n_violations += 1
            violation_rows.append({
                "t": t,
                "q_vr": queues["vr"], "q_embb": queues["embb"],
                "cap_vr": caps["vr"], "cap_embb": caps["embb"],
                "b_vr": b["vr"], "b_embb": b["embb"],
                "b_sum": b_sum,
            })

        # Execute allocation (NO budget enforcement) and advance queues
        for s in ["vr", "embb"]:
            mu = service_rate(b[s], cfg.k[s])
            queues[s] = step_queue(queues[s], arrivals[s][t], mu, cfg.q_max)

        # Shift demand history
        d_prev2 = dict(d_prev)
        d_prev = {"vr": arrivals["vr"][t], "embb": arrivals["embb"][t]}

    # Print violation examples (up to 10)
    if violation_rows:
        print(f"  {'t':>3}  {'q_vr':>6} {'q_embb':>7} "
              f"{'cap_vr':>7} {'cap_embb':>9} "
              f"{'b_vr':>6} {'b_embb':>7} {'sum':>7} {'B':>5} {'over?':>6}")
        print("  " + "-" * 72)
        for row in violation_rows[:10]:
            print(f"  {row['t']:3d}  {row['q_vr']:6.2f} {row['q_embb']:7.2f} "
                  f"{row['cap_vr']:7.2f} {row['cap_embb']:9.2f} "
                  f"{row['b_vr']:6.2f} {row['b_embb']:7.2f} "
                  f"{row['b_sum']:7.2f} {B:5.1f} {'YES':>6}")
        if len(violation_rows) > 10:
            print(f"  ... and {len(violation_rows) - 10} more")
    else:
        print("  (no budget violations observed)")

    rate = n_violations / T
    print(f"\n  Total: {n_violations}/{T} windows violated budget ({rate:.1%})")

    return {
        "n_violations": n_violations,
        "n_windows": T,
        "rate": rate,
        "all_local_ok": all_local_ok,
    }


if __name__ == "__main__":
    main()
