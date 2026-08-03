"""Phase 5 sanity checks for metrics.py.

Checks performed:
1. Manual 20-step loop with known inputs, verify summary by hand
2. Per-agent condition (rho=0.8): budget_viol_rate > 0
3. No-shield condition: budget_viol_rate == 0
4. Joint-QP condition: budget_viol_rate == 0
5. Cross-condition comparison table
"""

import numpy as np
from config import get_default_config
from demand import make_arrival_sequence
from dynamics import service_rate, step_queue, latency
from policy import proportional_fair, compute_per_agent_caps
from shields import no_shield, per_agent_shield, joint_qp_shield
from metrics import RunMetrics


def run_episode(cfg, condition, rho, seed):
    """Run one full episode and return the RunMetrics summary.

    condition: "no_shield" | "per_agent" | "joint_qp"
    """
    T = cfg.T
    B = cfg.B
    rng = np.random.default_rng(seed)

    arrivals = make_arrival_sequence(
        T=T, a_base=cfg.a_base, burst_prob=cfg.burst_prob,
        burst_amp=cfg.burst_amp, rho=rho, rng=rng,
    )

    queues = {"vr": 0.0, "embb": 0.0}
    d_prev = dict(cfg.a_base)
    d_prev2 = dict(cfg.a_base)
    metrics = RunMetrics(slice_keys=["vr", "embb"])

    for t in range(T):
        # --- Proposal + shield ---
        if condition == "no_shield":
            b_proposed = proportional_fair(d_prev, cfg.k, B)
            b, info = no_shield(b_proposed)

        elif condition == "per_agent":
            caps = compute_per_agent_caps(d_prev, d_prev2, cfg.k, B)
            b, info = per_agent_shield(queues, cfg.k, caps)

        elif condition == "joint_qp":
            b_proposed = proportional_fair(d_prev, cfg.k, B)
            b, info = joint_qp_shield(b_proposed, B, cfg.b_min, cfg.b_max)

        else:
            raise ValueError(f"Unknown condition: {condition}")

        # --- Compute service rates and latencies (pre-update) ---
        mu = {s: service_rate(b[s], cfg.k[s]) for s in b}
        L = {s: latency(queues[s], mu[s]) for s in b}

        # --- Record metrics ---
        metrics.record_step(
            t=t, b=b, q=queues, L=L, mu=mu,
            L_max=cfg.L_max, B=B, shield_info=info,
        )

        # --- Update queues ---
        for s in queues:
            queues[s] = step_queue(queues[s], arrivals[s][t], mu[s], cfg.q_max)

        # --- Shift demand history ---
        d_prev2 = dict(d_prev)
        d_prev = {"vr": arrivals["vr"][t], "embb": arrivals["embb"][t]}

    return metrics


def main():
    cfg = get_default_config()
    B = cfg.B

    print("=" * 70)
    print("PHASE 5 SANITY CHECKS")
    print("=" * 70)

    # --- Check 1: Manual 20-step loop with hand-verification ---------------
    print("\n-- CHECK 1: Manual 20-step loop (constant arrivals, no-shield) --\n")

    metrics = RunMetrics(slice_keys=["vr", "embb"])
    q_vr, q_embb = 0.0, 0.0
    # Use constant arrivals and proportional-fair policy
    a_vr, a_embb = 4.0, 3.0
    d_prev = {"vr": a_vr, "embb": a_embb}
    expected_total_mu_vr = 0.0
    expected_total_mu_embb = 0.0
    n_sla_vr = 0

    print(f"  {'t':>3}  {'b_vr':>6} {'b_embb':>7} {'sum_b':>6} "
          f"{'mu_vr':>6} {'mu_embb':>7} {'q_vr':>6} {'q_embb':>7} "
          f"{'L_vr':>6} {'L_embb':>7}")
    print("  " + "-" * 72)

    for t in range(20):
        b = proportional_fair(d_prev, cfg.k, B)
        b_out, info = no_shield(b)
        mu = {s: service_rate(b_out[s], cfg.k[s]) for s in b_out}
        L = {s: latency({"vr": q_vr, "embb": q_embb}[s], mu[s]) for s in b_out}

        metrics.record_step(
            t=t, b=b_out,
            q={"vr": q_vr, "embb": q_embb},
            L=L, mu=mu,
            L_max=cfg.L_max, B=B, shield_info=info,
        )

        expected_total_mu_vr += mu["vr"]
        expected_total_mu_embb += mu["embb"]
        if L["vr"] > cfg.L_max["vr"]:
            n_sla_vr += 1

        print(f"  {t:3d}  {b_out['vr']:6.2f} {b_out['embb']:7.2f} "
              f"{sum(b_out.values()):6.2f} "
              f"{mu['vr']:6.2f} {mu['embb']:7.2f} "
              f"{q_vr:6.2f} {q_embb:7.2f} "
              f"{L['vr']:6.2f} {L['embb']:7.2f}")

        # Update queues
        q_vr = step_queue(q_vr, a_vr, mu["vr"], cfg.q_max)
        q_embb = step_queue(q_embb, a_embb, mu["embb"], cfg.q_max)

        d_prev = {"vr": a_vr, "embb": a_embb}

    s = metrics.summary()
    print(f"\n  Summary:")
    for k, v in sorted(s.items()):
        print(f"    {k:30s} = {v:.6f}")

    # Verify hand-computed values
    print(f"\n  Hand-check total_service_vr: expected={expected_total_mu_vr:.4f}, "
          f"got={s['total_service_vr']:.4f}")
    assert abs(s["total_service_vr"] - expected_total_mu_vr) < 1e-9
    print(f"  Hand-check total_service_embb: expected={expected_total_mu_embb:.4f}, "
          f"got={s['total_service_embb']:.4f}")
    assert abs(s["total_service_embb"] - expected_total_mu_embb) < 1e-9

    assert s["budget_viol_rate"] == 0.0, "FAIL: no-shield should never violate budget"
    print("  budget_viol_rate = 0.0  PASS")
    assert s["shield_intervention_rate"] == 0.0, "FAIL: no_shield should never intervene"
    print("  shield_intervention_rate = 0.0  PASS")

    # With constant arrivals at (4,3) and B=10:
    # b_vr = 10*4/7 = 5.714, mu_vr = 1.5*5.714 = 8.571
    # arrival = 4 < mu = 8.571, so queue stays at 0, latency stays at 0
    assert s["sla_viol_rate_vr"] == 0.0
    assert s["sla_viol_rate_embb"] == 0.0
    print("  sla_viol_rate = 0.0 for both slices (arrivals < service)  PASS")

    # --- Check 2: Per-agent with rho=0.8 -> violations -------------------
    print("\n-- CHECK 2: per_agent (rho=0.8) -> budget violations --\n")
    m = run_episode(cfg, "per_agent", rho=0.8, seed=42)
    s = m.summary()
    print(f"  budget_viol_rate = {s['budget_viol_rate']:.4f}")
    print(f"  sla_viol_rate_vr = {s['sla_viol_rate_vr']:.4f}")
    print(f"  sla_viol_rate_embb = {s['sla_viol_rate_embb']:.4f}")
    print(f"  total_service = {s['total_service']:.2f}")
    print(f"  shield_intervention_rate = {s['shield_intervention_rate']:.4f}")
    assert s["budget_viol_rate"] > 0.0, "FAIL: per_agent should have budget violations"
    print("  PASS (budget violations detected)")

    # --- Check 3: No-shield -> no budget violations -----------------------
    print("\n-- CHECK 3: no_shield (rho=0.8) -> zero budget violations --\n")
    m = run_episode(cfg, "no_shield", rho=0.8, seed=42)
    s = m.summary()
    print(f"  budget_viol_rate = {s['budget_viol_rate']:.4f}")
    print(f"  sla_viol_rate_avg = {s['sla_viol_rate_avg']:.4f}")
    print(f"  total_service = {s['total_service']:.2f}")
    assert s["budget_viol_rate"] == 0.0, "FAIL: no-shield should never violate budget"
    print("  PASS")

    # --- Check 4: Joint-QP -> no budget violations ------------------------
    print("\n-- CHECK 4: joint_qp (rho=0.8) -> zero budget violations --\n")
    m = run_episode(cfg, "joint_qp", rho=0.8, seed=42)
    s = m.summary()
    print(f"  budget_viol_rate = {s['budget_viol_rate']:.4f}")
    print(f"  sla_viol_rate_avg = {s['sla_viol_rate_avg']:.4f}")
    print(f"  total_service = {s['total_service']:.2f}")
    print(f"  shield_intervention_rate = {s['shield_intervention_rate']:.4f}")
    print(f"  qp_infeasibility_rate = {s['qp_infeasibility_rate']:.4f}")
    assert s["budget_viol_rate"] == 0.0, "FAIL: joint_qp should never violate budget"
    assert s["qp_infeasibility_rate"] == 0.0, "FAIL: QP should be feasible with b_min=0"
    print("  PASS")

    # --- Check 5: Cross-condition comparison ------------------------------
    print("\n-- CHECK 5: Cross-condition comparison table (rho=0.8, seed=42) --\n")

    conditions = ["no_shield", "per_agent", "joint_qp"]
    summaries = {}
    for cond in conditions:
        m = run_episode(cfg, cond, rho=0.8, seed=42)
        summaries[cond] = m.summary()

    header_keys = [
        "budget_viol_rate", "sla_viol_rate_avg",
        "total_service", "mean_latency_vr", "mean_latency_embb",
        "shield_intervention_rate",
    ]
    # Print table
    col_w = 12
    print(f"  {'metric':<28s}", end="")
    for cond in conditions:
        print(f"  {cond:>{col_w}s}", end="")
    print()
    print("  " + "-" * (28 + (col_w + 2) * len(conditions)))
    for key in header_keys:
        print(f"  {key:<28s}", end="")
        for cond in conditions:
            val = summaries[cond][key]
            print(f"  {val:>{col_w}.4f}", end="")
        print()

    # Verify expected pattern
    assert summaries["no_shield"]["budget_viol_rate"] == 0.0
    assert summaries["per_agent"]["budget_viol_rate"] > 0.0
    assert summaries["joint_qp"]["budget_viol_rate"] == 0.0
    print("\n  Expected pattern confirmed:")
    print("    no_shield:  budget_viol=0, baseline SLA")
    print("    per_agent:  budget_viol>0 (corr bursts)")
    print("    joint_qp:   budget_viol=0, competitive SLA")
    print("  PASS")

    print("\n" + "=" * 70)
    print("PHASE 5 SANITY CHECKS COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
