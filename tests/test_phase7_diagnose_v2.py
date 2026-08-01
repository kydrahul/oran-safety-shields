"""Diagnostic script: decomposes latency harm under physical scale-down.

Checks:
1. Verifies no_shield and joint_qp NEVER trigger the b_sum > B branch.
2. Analyzes individual violation events to see who suffers from the scale-down.
"""

import numpy as np
from config import get_default_config
from demand import make_arrival_sequence
from dynamics import service_rate, step_queue, latency
from policy import proportional_fair, compute_per_agent_caps
from shields import no_shield, per_agent_shield, joint_qp_shield


def run_diagnostics(cfg, condition, rho, seed):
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
    
    n_scale_downs = 0
    violation_details = []

    for t in range(T):
        # --- Proposal + shield ---
        if condition == "no_shield":
            b_proposed = proportional_fair(d_prev, B)
            b, info = no_shield(b_proposed)
        elif condition == "per_agent":
            caps = compute_per_agent_caps(d_prev, d_prev2, B)
            b, info = per_agent_shield(queues, cfg.k, caps)
        elif condition == "joint_qp":
            b_proposed = proportional_fair(d_prev, B)
            b, info = joint_qp_shield(b_proposed, B, cfg.b_min, cfg.b_max)

        # --- Physical constraint enforcement ---
        b_sum = sum(b.values())
        if b_sum > B + 1e-9:
            b_exec = {s: b[s] * (B / b_sum) for s in b}
            n_scale_downs += 1
            is_violation = True
        else:
            b_exec = dict(b)
            is_violation = False

        mu = {s: service_rate(b_exec[s], cfg.k[s]) for s in b_exec}
        L = {s: latency(queues[s], mu[s]) for s in b_exec}

        if is_violation and condition == "per_agent":
            # For per_agent, determine who was capped
            # A slice is capped if its request q/k was larger than its cap
            vr_req = queues["vr"] / cfg.k["vr"] if cfg.k["vr"] > 0 else 0
            embb_req = queues["embb"] / cfg.k["embb"] if cfg.k["embb"] > 0 else 0
            
            vr_capped = vr_req > caps["vr"] + 1e-9
            embb_capped = embb_req > caps["embb"] + 1e-9
            
            # Un-scaled mu (what the slice THOUGHT it was getting)
            mu_ideal_vr = service_rate(b["vr"], cfg.k["vr"])
            mu_ideal_embb = service_rate(b["embb"], cfg.k["embb"])
            
            # Latency if physical scale-down didn't happen
            L_ideal_vr = latency(queues["vr"], mu_ideal_vr)
            L_ideal_embb = latency(queues["embb"], mu_ideal_embb)

            violation_details.append({
                "t": t,
                "q_vr": queues["vr"], "q_embb": queues["embb"],
                "vr_capped": vr_capped, "embb_capped": embb_capped,
                "b_sum": b_sum,
                "L_ideal_vr": L_ideal_vr, "L_ideal_embb": L_ideal_embb,
                "L_vr": L["vr"], "L_embb": L["embb"],
            })

        for s in queues:
            queues[s] = step_queue(queues[s], arrivals[s][t], mu[s], cfg.q_max)

        d_prev2 = dict(d_prev)
        d_prev = {"vr": arrivals["vr"][t], "embb": arrivals["embb"][t]}

    return n_scale_downs, violation_details


def main():
    cfg = get_default_config()
    
    print("=" * 70)
    print("DIAGNOSTICS: LATENCY HARM & SCALE-DOWN")
    print("=" * 70)

    # 1. Verify no_shield and joint_qp never trigger scale-down
    print("\n-- 1. Verifying Scale-Down Triggers --\n")
    for cond in ["no_shield", "joint_qp"]:
        n_scales, _ = run_diagnostics(cfg, cond, rho=0.8, seed=42)
        print(f"  {cond:12s}: {n_scales} scale-downs")
        assert n_scales == 0, f"FAIL: {cond} triggered the scale-down logic!"
    print("  PASS: no_shield and joint_qp never trigger b_sum > B branch.")

    # 2. Decompose latency harm in per_agent
    print("\n-- 2. Decomposing Latency Harm in per_agent --\n")
    n_scales, details = run_diagnostics(cfg, "per_agent", rho=0.8, seed=42)
    print(f"  per_agent   : {n_scales} scale-downs (violations)\n")

    print(f"  {'t':>3} | {'Capped Slice(s)':>18} | {'b_sum':>6} | "
          f"{'L_vr (Ideal->Real)':>18} | {'L_embb (Ideal->Real)':>20}")
    print("  " + "-" * 75)

    n_embb_suffers_most = 0
    n_vr_suffers_most = 0
    n_both_suffer_equally = 0

    for d in details:
        capped = []
        if d["vr_capped"]: capped.append("VR")
        if d["embb_capped"]: capped.append("eMBB")
        capped_str = "+".join(capped) if capped else "None"

        # Calculate latency penalty (Real L - Ideal L)
        penalty_vr = d["L_vr"] - d["L_ideal_vr"]
        penalty_embb = d["L_embb"] - d["L_ideal_embb"]
        
        if penalty_embb > penalty_vr + 0.1:
            n_embb_suffers_most += 1
        elif penalty_vr > penalty_embb + 0.1:
            n_vr_suffers_most += 1
        else:
            n_both_suffer_equally += 1

        print(f"  {d['t']:3d} | {capped_str:>18s} | {d['b_sum']:6.2f} | "
              f"{d['L_ideal_vr']:6.2f} -> {d['L_vr']:6.2f} | "
              f"{d['L_ideal_embb']:8.2f} -> {d['L_embb']:6.2f}")

    print(f"\n  Summary across {len(details)} violations:")
    print(f"    eMBB suffers larger latency penalty: {n_embb_suffers_most}")
    print(f"    VR suffers larger latency penalty:   {n_vr_suffers_most}")
    print(f"    Both suffer roughly equally:         {n_both_suffer_equally}")


if __name__ == "__main__":
    main()
