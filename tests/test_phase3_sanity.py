"""Phase 3 sanity checks for policy.py.

Checks performed:
1. proportional_fair: basic allocation, equal-split fallback, sum == B
2. compute_per_agent_caps: stable demands -> caps sum to B
3. compute_per_agent_caps: demand shift (burst) -> caps sum to > B
4. compute_per_agent_caps: zero demands -> equal split fallback
5. Numerical verification: caps sum to exactly B under stable demand
6. Concrete burst scenario showing the over-budget mechanism
"""

import numpy as np
from config import get_default_config
from demand import make_arrival_sequence
from policy import proportional_fair, compute_per_agent_caps


def main():
    cfg = get_default_config()
    B = cfg.B

    print("=" * 70)
    print("PHASE 3 SANITY CHECKS")
    print("=" * 70)

    # --- Check 1: proportional_fair basics --------------------------------
    print("\n-- CHECK 1: proportional_fair basics --\n")

    # 1a: Normal split
    b = proportional_fair({"vr": 6.0, "embb": 4.0}, B)
    print(f"  demands=(6,4), B=10 -> b_vr={b['vr']:.4f}, b_embb={b['embb']:.4f}")
    assert abs(b["vr"] - 6.0) < 1e-9, f"FAIL: expected 6.0, got {b['vr']}"
    assert abs(b["embb"] - 4.0) < 1e-9, f"FAIL: expected 4.0, got {b['embb']}"
    assert abs(sum(b.values()) - B) < 1e-12, f"FAIL: sum != B"
    print("  PASS")

    # 1b: Equal split fallback (all zeros)
    b = proportional_fair({"vr": 0.0, "embb": 0.0}, B)
    print(f"  demands=(0,0), B=10 -> b_vr={b['vr']:.4f}, b_embb={b['embb']:.4f}")
    assert abs(b["vr"] - 5.0) < 1e-9
    assert abs(b["embb"] - 5.0) < 1e-9
    assert abs(sum(b.values()) - B) < 1e-12
    print("  PASS")

    # 1c: One-sided demand
    b = proportional_fair({"vr": 10.0, "embb": 0.0}, B)
    print(f"  demands=(10,0), B=10 -> b_vr={b['vr']:.4f}, b_embb={b['embb']:.4f}")
    assert abs(b["vr"] - 10.0) < 1e-9
    assert abs(b["embb"] - 0.0) < 1e-9
    assert abs(sum(b.values()) - B) < 1e-12
    print("  PASS")

    # 1d: Sum always == B across random inputs
    rng = np.random.default_rng(0)
    max_drift = 0.0
    for _ in range(10000):
        d = {"vr": rng.uniform(0, 20), "embb": rng.uniform(0, 20)}
        b = proportional_fair(d, B)
        drift = abs(sum(b.values()) - B)
        if drift > max_drift:
            max_drift = drift
    print(f"  10000 random demands: max |sum(b) - B| = {max_drift:.2e}  (expect < 1e-12)")
    assert max_drift < 1e-12, f"FAIL: drift too large: {max_drift}"
    print("  PASS")

    # --- Check 2: compute_per_agent_caps -- stable demands ----------------
    print("\n-- CHECK 2: per_agent_caps -- stable demands (caps should sum to B) --\n")

    # Stable: d(t-1) == d(t-2)
    d_prev = {"vr": 6.0, "embb": 4.0}
    d_prev2 = {"vr": 6.0, "embb": 4.0}  # same as t-1
    caps = compute_per_agent_caps(d_prev, d_prev2, B)
    cap_sum = sum(caps.values())
    print(f"  d(t-1)=(6,4), d(t-2)=(6,4)")
    print(f"  caps: vr={caps['vr']:.4f}, embb={caps['embb']:.4f}, sum={cap_sum:.4f}")
    # VR cap: 10 * 6 / (6 + 4) = 6.0
    # eMBB cap: 10 * 4 / (4 + 6) = 4.0
    # sum = 10.0
    assert abs(cap_sum - B) < 1e-9, f"FAIL: expected sum={B}, got {cap_sum}"
    print("  PASS (caps sum to B under stable demand)")

    # Another stable case
    d_prev = {"vr": 8.0, "embb": 2.0}
    d_prev2 = {"vr": 8.0, "embb": 2.0}
    caps = compute_per_agent_caps(d_prev, d_prev2, B)
    cap_sum = sum(caps.values())
    print(f"  d(t-1)=(8,2), d(t-2)=(8,2) -> sum={cap_sum:.4f}")
    assert abs(cap_sum - B) < 1e-9
    print("  PASS")

    # --- Check 3: compute_per_agent_caps -- demand shift -> sum > B -------
    print("\n-- CHECK 3: per_agent_caps -- demand shift (caps should sum > B) --\n")

    # Scenario: both slices were quiet at t-2, both burst at t-1
    d_prev = {"vr": 10.0, "embb": 9.0}   # burst at t-1
    d_prev2 = {"vr": 4.0, "embb": 3.0}   # quiet at t-2
    caps = compute_per_agent_caps(d_prev, d_prev2, B)
    cap_sum = sum(caps.values())
    print(f"  d(t-1)=(10,9) [burst], d(t-2)=(4,3) [quiet]")
    print(f"  VR cap: B*10/(10+3) = {B*10/(10+3):.4f}")
    print(f"  eMBB cap: B*9/(9+4) = {B*9/(9+4):.4f}")
    print(f"  caps: vr={caps['vr']:.4f}, embb={caps['embb']:.4f}, sum={cap_sum:.4f}")
    print(f"  OVER BUDGET by {cap_sum - B:.4f}")
    assert cap_sum > B, f"FAIL: expected sum > B={B}, got {cap_sum}"
    print("  PASS (caps exceed B under demand shift)")

    # Reverse: both slices burst at t-2, quiet at t-1 -> sum < B
    d_prev = {"vr": 4.0, "embb": 3.0}    # quiet at t-1
    d_prev2 = {"vr": 10.0, "embb": 9.0}  # burst at t-2
    caps = compute_per_agent_caps(d_prev, d_prev2, B)
    cap_sum = sum(caps.values())
    print(f"\n  d(t-1)=(4,3) [quiet], d(t-2)=(10,9) [burst]")
    print(f"  caps: vr={caps['vr']:.4f}, embb={caps['embb']:.4f}, sum={cap_sum:.4f}")
    print(f"  UNDER BUDGET by {B - cap_sum:.4f}")
    assert cap_sum < B, f"FAIL: expected sum < B={B}, got {cap_sum}"
    print("  PASS (caps sum < B when demand drops)")

    # --- Check 4: Zero demand fallback ------------------------------------
    print("\n-- CHECK 4: per_agent_caps -- zero demand fallback --\n")

    caps = compute_per_agent_caps({"vr": 0.0, "embb": 0.0},
                                  {"vr": 0.0, "embb": 0.0}, B)
    print(f"  all zeros -> caps: vr={caps['vr']:.4f}, embb={caps['embb']:.4f}")
    assert abs(caps["vr"] - 5.0) < 1e-9
    assert abs(caps["embb"] - 5.0) < 1e-9
    print("  PASS")

    # Partial zero: one agent's own demand is 0
    caps = compute_per_agent_caps({"vr": 0.0, "embb": 5.0},
                                  {"vr": 3.0, "embb": 0.0}, B)
    print(f"  d_prev=(0,5), d_prev2=(3,0)")
    print(f"  VR cap: B*0/(0+0) -> fallback = {caps['vr']:.4f}")
    print(f"  eMBB cap: B*5/(5+3) = {caps['embb']:.4f}")
    # VR: d_own=0, d_cross=d_prev2["embb"]=0 -> denom=0 -> fallback B/2=5
    # eMBB: d_own=5, d_cross=d_prev2["vr"]=3 -> 10*5/8 = 6.25
    assert abs(caps["vr"] - 5.0) < 1e-9
    assert abs(caps["embb"] - 6.25) < 1e-9
    print("  PASS")

    # --- Check 5: Numerical stability across random inputs ----------------
    print("\n-- CHECK 5: Stable demand -> caps sum to B (10000 random trials) --\n")
    rng = np.random.default_rng(42)
    max_drift = 0.0
    for _ in range(10000):
        d = {"vr": rng.uniform(0.1, 20), "embb": rng.uniform(0.1, 20)}
        caps = compute_per_agent_caps(d, d, B)  # stable: d(t-1) == d(t-2)
        drift = abs(sum(caps.values()) - B)
        if drift > max_drift:
            max_drift = drift
    print(f"  max |sum(caps) - B| = {max_drift:.2e}  (expect < 1e-12)")
    assert max_drift < 1e-12, f"FAIL: drift too large: {max_drift}"
    print("  PASS")

    # --- Check 6: Full burst scenario with real arrival sequences ---------
    print("\n-- CHECK 6: Concrete burst scenario with arrival sequences --\n")
    print("  Simulating T=100, rho=0.8: tracking cap sums across windows\n")

    arrivals = make_arrival_sequence(
        T=100, a_base=cfg.a_base, burst_prob=cfg.burst_prob,
        burst_amp=cfg.burst_amp, rho=0.8, rng=np.random.default_rng(99),
    )

    # Track demands and cap sums across windows
    # Use arrivals as proxy for "realized demand" (which they are in this model)
    n_over = 0
    n_under = 0
    n_exact = 0
    print(f"  {'t':>3}  {'d_vr(t-1)':>10} {'d_embb(t-1)':>12} "
          f"{'d_vr(t-2)':>10} {'d_embb(t-2)':>12} "
          f"{'cap_vr':>8} {'cap_embb':>9} {'sum':>8} {'status':>8}")
    print("  " + "-" * 95)

    for t in range(2, 100):
        d_prev = {"vr": arrivals["vr"][t - 1], "embb": arrivals["embb"][t - 1]}
        d_prev2 = {"vr": arrivals["vr"][t - 2], "embb": arrivals["embb"][t - 2]}
        caps = compute_per_agent_caps(d_prev, d_prev2, B)
        cap_sum = sum(caps.values())

        if cap_sum > B + 1e-9:
            status = "OVER"
            n_over += 1
        elif cap_sum < B - 1e-9:
            status = "UNDER"
            n_under += 1
        else:
            status = "exact"
            n_exact += 1

        # Print only interesting rows (over-budget or first few)
        if status == "OVER" or t < 7:
            print(f"  {t:3d}  {d_prev['vr']:10.2f} {d_prev['embb']:12.2f} "
                  f"{d_prev2['vr']:10.2f} {d_prev2['embb']:12.2f} "
                  f"{caps['vr']:8.2f} {caps['embb']:9.2f} {cap_sum:8.2f} {status:>8}")

    total = n_over + n_under + n_exact
    print(f"\n  Summary (T=100, t=2..99, {total} windows):")
    print(f"    OVER budget:  {n_over:3d} ({100*n_over/total:.1f}%)")
    print(f"    UNDER budget: {n_under:3d} ({100*n_under/total:.1f}%)")
    print(f"    Exact:        {n_exact:3d} ({100*n_exact/total:.1f}%)")

    if n_over > 0:
        print("  PASS -- over-budget caps observed under correlated bursts")
    else:
        print("  WARNING -- no over-budget caps observed! "
              "Mechanism may not work as intended.")

    print("\n" + "=" * 70)
    print("PHASE 3 SANITY CHECKS COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
