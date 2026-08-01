"""Phase 1 sanity checks for config.py and demand.py.

Checks performed:
1. Print arrival sequences for T=50, rho=0 and rho=1 side by side
2. Verify empirical burst rate ~ burst_prob (0.15)
3. Verify Pearson correlation ~ 0 (rho=0) and ~ 0.8 (rho=0.8)
4. Run multiple seeds to get stable correlation estimates
"""

import numpy as np
from config import SimConfig, get_default_config
from demand import make_arrival_sequence


def main():
    cfg = get_default_config()
    print("=" * 70)
    print("PHASE 1 SANITY CHECKS")
    print("=" * 70)

    # --- Check 1: Print arrival sequences side-by-side --------------------
    print("\n-- CHECK 1: Arrival sequences (T=50, seed=42) --\n")
    rng_0 = np.random.default_rng(42)
    rng_1 = np.random.default_rng(42)

    arr_uncorr = make_arrival_sequence(
        T=50, a_base=cfg.a_base, burst_prob=cfg.burst_prob,
        burst_amp=cfg.burst_amp, rho=0.0, rng=rng_0,
    )
    arr_corr = make_arrival_sequence(
        T=50, a_base=cfg.a_base, burst_prob=cfg.burst_prob,
        burst_amp=cfg.burst_amp, rho=1.0, rng=rng_1,
    )

    print(f"{'t':>3}  {'r=0 VR':>8} {'r=0 eMBB':>9}  |  {'r=1 VR':>8} {'r=1 eMBB':>9}")
    print("-" * 55)
    for t in range(50):
        print(
            f"{t:3d}  {arr_uncorr['vr'][t]:8.2f} {arr_uncorr['embb'][t]:9.2f}"
            f"  |  {arr_corr['vr'][t]:8.2f} {arr_corr['embb'][t]:9.2f}"
        )

    # --- Check 2: Empirical burst rate ------------------------------------
    print("\n-- CHECK 2: Empirical burst rate (T=10000, seed=0) --\n")
    T_large = 10_000
    rng = np.random.default_rng(0)
    arr = make_arrival_sequence(
        T=T_large, a_base=cfg.a_base, burst_prob=cfg.burst_prob,
        burst_amp=cfg.burst_amp, rho=0.5, rng=rng,
    )
    # A window is "bursting" if arrival > a_base + burst_amp*0.3
    # (any nonzero burst contribution pushes it well above baseline)
    for s in ["vr", "embb"]:
        threshold = cfg.a_base[s] + cfg.burst_amp * 0.3
        burst_count = np.sum(arr[s] > threshold)
        empirical_rate = burst_count / T_large
        # Expected: P(burst_s > 0.3) under rho=0.5
        # burst_s = 0.5*Z + 0.5*eps_s
        # burst_s > 0.3 when Z=1 or eps_s=1 (or both)
        # P(burst_s > 0) = 1 - P(Z=0)*P(eps=0) = 1 - 0.85*0.85 = 0.2775
        print(f"  {s:5s}: empirical burst rate = {empirical_rate:.4f}"
              f"  (expect ~0.28 for rho=0.5 with this threshold)")

    # More direct check: count how many windows have Z=1 by detecting
    # simultaneous high arrivals at rho=1
    print("\n  Direct burst rate check at rho=1.0 (shared shock only):")
    rng = np.random.default_rng(1)
    arr_r1 = make_arrival_sequence(
        T=T_large, a_base=cfg.a_base, burst_prob=cfg.burst_prob,
        burst_amp=cfg.burst_amp, rho=1.0, rng=rng,
    )
    # At rho=1, burst_s = Z for all s, so both slices burst together
    both_high = np.sum(
        (arr_r1["vr"] > cfg.a_base["vr"] + 0.5)
        & (arr_r1["embb"] > cfg.a_base["embb"] + 0.5)
    )
    shared_burst_rate = both_high / T_large
    print(f"  Simultaneous burst rate = {shared_burst_rate:.4f}"
          f"  (expect ~ {cfg.burst_prob:.2f})")

    # --- Check 3: Pearson correlation -------------------------------------
    print("\n-- CHECK 3: Pearson correlation across multiple seeds --\n")
    T_corr = 5000
    n_trials = 20

    for rho_test in [0.0, 0.8, 1.0]:
        correlations = []
        for seed in range(n_trials):
            rng = np.random.default_rng(seed + 1000)
            arr = make_arrival_sequence(
                T=T_corr, a_base=cfg.a_base, burst_prob=cfg.burst_prob,
                burst_amp=cfg.burst_amp, rho=rho_test, rng=rng,
            )
            r = np.corrcoef(arr["vr"], arr["embb"])[0, 1]
            correlations.append(r)
        mean_r = np.mean(correlations)
        std_r = np.std(correlations)
        print(f"  rho = {rho_test:.1f}:  mean Pearson r = {mean_r:+.4f}"
              f"  (std = {std_r:.4f}, n_trials = {n_trials})")

    # --- Check 4: Visual burst synchronization (text summary) -------------
    print("\n-- CHECK 4: Burst synchronization spot check (T=30, seed=7) --\n")
    rng = np.random.default_rng(7)
    arr_sync = make_arrival_sequence(
        T=30, a_base=cfg.a_base, burst_prob=cfg.burst_prob,
        burst_amp=cfg.burst_amp, rho=1.0, rng=rng,
    )
    print(f"{'t':>3}  {'VR':>8} {'eMBB':>8}  {'VR burst?':>10} {'eMBB burst?':>11}")
    print("-" * 50)
    for t in range(30):
        vr_burst = "YES" if arr_sync["vr"][t] > cfg.a_base["vr"] + 1.0 else ""
        embb_burst = "YES" if arr_sync["embb"][t] > cfg.a_base["embb"] + 1.0 else ""
        print(
            f"{t:3d}  {arr_sync['vr'][t]:8.2f} {arr_sync['embb'][t]:8.2f}"
            f"  {vr_burst:>10} {embb_burst:>11}"
        )

    print("\n" + "=" * 70)
    print("PHASE 1 SANITY CHECKS COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
