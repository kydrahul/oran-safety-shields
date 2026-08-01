"""Diagnostic script to investigate zero SLA violations in Phase 7.

Addresses the following:
1. Print detailed step-by-step state during 5-10 budget violations.
2. Check if queues accumulate backlog during/after violations.
3. Print queue trajectory 10-15 steps around a violation.
4. Compare total demand vs total service capacity (baseline and burst).
"""

import numpy as np
from config import get_default_config
from demand import make_arrival_sequence
from dynamics import service_rate, step_queue, latency
from policy import compute_per_agent_caps
from shields import per_agent_shield

def main():
    cfg = get_default_config()
    B = cfg.B
    T = cfg.T
    rho = 0.8
    seed = 42

    print("=" * 70)
    print("DIAGNOSTICS: SLA VIOLATION ANALYSIS")
    print("=" * 70)

    # 4. System Capacity Analysis
    print("\n-- 4. System Capacity Analysis --\n")
    print(f"  Budget B = {B}")
    print(f"  k_vr = {cfg.k['vr']}, k_embb = {cfg.k['embb']}")
    print(f"  Base demand: vr={cfg.a_base['vr']}, embb={cfg.a_base['embb']}")
    print(f"  Burst amplitude: {cfg.burst_amp}")

    # Baseline proportional split
    b_base_vr = B * cfg.a_base["vr"] / (cfg.a_base["vr"] + cfg.a_base["embb"])
    b_base_embb = B * cfg.a_base["embb"] / (cfg.a_base["vr"] + cfg.a_base["embb"])
    mu_base_vr = b_base_vr * cfg.k["vr"]
    mu_base_embb = b_base_embb * cfg.k["embb"]
    
    print("\n  Baseline capacity (proportional split):")
    print(f"    b_vr={b_base_vr:.2f} -> mu_vr={mu_base_vr:.2f} (demand {cfg.a_base['vr']})")
    print(f"    b_embb={b_base_embb:.2f} -> mu_embb={mu_base_embb:.2f} (demand {cfg.a_base['embb']})")
    
    # Burst capacity
    d_burst_vr = cfg.a_base["vr"] + cfg.burst_amp
    d_burst_embb = cfg.a_base["embb"] + cfg.burst_amp
    b_burst_vr = B * d_burst_vr / (d_burst_vr + d_burst_embb)
    b_burst_embb = B * d_burst_embb / (d_burst_vr + d_burst_embb)
    mu_burst_vr = b_burst_vr * cfg.k["vr"]
    mu_burst_embb = b_burst_embb * cfg.k["embb"]

    print("\n  Burst capacity (proportional split):")
    print(f"    Burst demand: vr={d_burst_vr}, embb={d_burst_embb}")
    print(f"    b_vr={b_burst_vr:.2f} -> mu_vr={mu_burst_vr:.2f}")
    print(f"    b_embb={b_burst_embb:.2f} -> mu_embb={mu_burst_embb:.2f}")
    print(f"    Deficit: vr={d_burst_vr - mu_burst_vr:.2f}, embb={d_burst_embb - mu_burst_embb:.2f}")

    # Run Simulation
    rng = np.random.default_rng(seed)
    arrivals = make_arrival_sequence(
        T=T, a_base=cfg.a_base, burst_prob=cfg.burst_prob,
        burst_amp=cfg.burst_amp, rho=rho, rng=rng,
    )

    queues = {"vr": 0.0, "embb": 0.0}
    d_prev = dict(cfg.a_base)
    d_prev2 = dict(cfg.a_base)
    
    history = []
    violation_times = []

    for t in range(T):
        q_vr_t = queues["vr"]
        q_embb_t = queues["embb"]
        
        a_vr = arrivals["vr"][t]
        a_embb = arrivals["embb"][t]

        caps = compute_per_agent_caps(d_prev, d_prev2, B)
        
        # In per_agent_shield, the queue used for proposal is the current queue
        # However, the proposal is based on q/k.
        # Wait, the prompt specification for step_queue is:
        # q(t+1) = max(0, q(t) + a(t) - mu(t))
        # But per_agent_shield does:
        # greedy_request = queues[s] / k[s]
        # This means the agent requests resources to drain ONLY the CURRENT queue q(t),
        # completely ignoring the arriving demand a(t) in the same window!
        
        b, _ = per_agent_shield(queues, cfg.k, caps)
        b_sum = sum(b.values())
        
        mu_vr = service_rate(b["vr"], cfg.k["vr"])
        mu_embb = service_rate(b["embb"], cfg.k["embb"])
        
        L_vr = latency(queues["vr"], mu_vr)
        L_embb = latency(queues["embb"], mu_embb)
        
        q_vr_next = step_queue(queues["vr"], a_vr, mu_vr, cfg.q_max)
        q_embb_next = step_queue(queues["embb"], a_embb, mu_embb, cfg.q_max)
        
        if b_sum > B + 1e-9:
            violation_times.append(t)

        history.append({
            "t": t,
            "q_vr": q_vr_t, "q_embb": q_embb_t,
            "a_vr": a_vr, "a_embb": a_embb,
            "b_vr": b["vr"], "b_embb": b["embb"], "b_sum": b_sum,
            "mu_vr": mu_vr, "mu_embb": mu_embb,
            "L_vr": L_vr, "L_embb": L_embb,
            "q_vr_next": q_vr_next, "q_embb_next": q_embb_next,
            "cap_vr": caps["vr"], "cap_embb": caps["embb"]
        })
        
        queues["vr"] = q_vr_next
        queues["embb"] = q_embb_next
        d_prev2 = dict(d_prev)
        d_prev = {"vr": a_vr, "embb": a_embb}

    # 1. & 2. Print details for 5-10 budget violations
    print("\n-- 1. Detailed State During Budget Violations --\n")
    print(f"Found {len(violation_times)} violations. Showing first 5.")
    
    for t in violation_times[:5]:
        st = history[t]
        print(f"  t = {st['t']}")
        print(f"    Queue before: q_vr={st['q_vr']:.2f}, q_embb={st['q_embb']:.2f}")
        print(f"    Arrivals:     a_vr={st['a_vr']:.2f}, a_embb={st['a_embb']:.2f}")
        print(f"    Caps:         cap_vr={st['cap_vr']:.2f}, cap_embb={st['cap_embb']:.2f}")
        print(f"    Allocation:   b_vr={st['b_vr']:.2f}, b_embb={st['b_embb']:.2f} (sum={st['b_sum']:.2f} vs B={B})")
        print(f"    Service Rate: mu_vr={st['mu_vr']:.2f}, mu_embb={st['mu_embb']:.2f}")
        print(f"    Latency:      L_vr={st['L_vr']:.2f}, L_embb={st['L_embb']:.2f}")
        print(f"    Queue next:   q_vr={st['q_vr_next']:.2f}, q_embb={st['q_embb_next']:.2f}")
        print()

    # 3. Queue trajectory around a violation
    if violation_times:
        target_t = violation_times[0]
        start_t = max(0, target_t - 10)
        end_t = min(T, target_t + 11)
        
        print(f"\n-- 3. Queue Trajectory Around Violation at t={target_t} --\n")
        print(f"  {'t':>3}  {'q_vr':>6}  {'a_vr':>6}  {'mu_vr':>6}  {'L_vr':>6} | "
              f"{'q_embb':>6}  {'a_embb':>6}  {'mu_embb':>7}  {'L_embb':>6} | {'b_sum':>6}")
        print("  " + "-" * 85)
        
        for t in range(start_t, end_t):
            st = history[t]
            mark = "*" if t in violation_times else " "
            print(f"{mark} {st['t']:3d}  {st['q_vr']:6.2f}  {st['a_vr']:6.2f}  {st['mu_vr']:6.2f}  {st['L_vr']:6.2f} | "
                  f"{st['q_embb']:6.2f}  {st['a_embb']:6.2f}  {st['mu_embb']:7.2f}  {st['L_embb']:6.2f} | {st['b_sum']:6.2f}")


if __name__ == "__main__":
    main()
