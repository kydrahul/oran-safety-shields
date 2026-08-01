"""Phase 2 sanity checks for dynamics.py.

Checks performed:
1. Constant arrival=5, b=4, k=1.5 -> mu=6 -> queue drains
2. Constant arrival=8, b=4, k=1.5 -> mu=6 -> queue grows
3. Queue clamps at q_max and never goes negative
4. Latency spikes on ramp-up, recovers on ramp-down
5. Dynamics accept over-budget allocations without error
"""

from dynamics import service_rate, step_queue, latency


def main():
    print("=" * 70)
    print("PHASE 2 SANITY CHECKS")
    print("=" * 70)

    q_max = 100.0

    # --- Check 1: Queue drains (arrival < service) ------------------------
    print("\n-- CHECK 1: Queue drains (arrival=5, b=4, k=1.5 -> mu=6) --\n")
    mu = service_rate(b_s=4.0, k_s=1.5)
    print(f"  service_rate(b=4, k=1.5) = {mu:.2f}  (expect 6.00)")
    assert abs(mu - 6.0) < 1e-9, f"FAIL: expected 6.0, got {mu}"

    q = 20.0  # start with some backlog; net drain = mu - arrival = 6 - 5 = 1/step
    print(f"\n  {'t':>3}  {'q':>8}  {'arrival':>8}  {'mu':>8}  {'q_next':>8}  {'L':>8}")
    print("  " + "-" * 50)
    for t in range(25):  # 20 steps to drain from 20, plus margin
        L = latency(q, mu)
        q_next = step_queue(q, arrival=5.0, mu=mu, q_max=q_max)
        print(f"  {t:3d}  {q:8.2f}  {5.0:8.2f}  {mu:8.2f}  {q_next:8.2f}  {L:8.2f}")
        q = q_next

    print(f"\n  Final queue = {q:.2f}  (expect 0.00 -- queue drained)")
    assert q == 0.0, f"FAIL: queue should have drained to 0, got {q}"
    print("  PASS")

    # --- Check 2: Queue grows (arrival > service) -------------------------
    print("\n-- CHECK 2: Queue grows (arrival=8, b=4, k=1.5 -> mu=6) --\n")
    q = 0.0
    print(f"  {'t':>3}  {'q':>8}  {'arrival':>8}  {'mu':>8}  {'q_next':>8}  {'L':>8}")
    print("  " + "-" * 50)
    for t in range(15):
        L = latency(q, mu)
        q_next = step_queue(q, arrival=8.0, mu=mu, q_max=q_max)
        print(f"  {t:3d}  {q:8.2f}  {8.0:8.2f}  {mu:8.2f}  {q_next:8.2f}  {L:8.2f}")
        q = q_next

    print(f"\n  Final queue = {q:.2f}  (expect 30.00 = 15 steps * 2.0 net growth)")
    assert q == 30.0, f"FAIL: expected 30.0, got {q}"
    print("  PASS")

    # --- Check 3: Queue clamps at q_max and never goes negative -----------
    print("\n-- CHECK 3: Queue clamping --\n")

    # 3a: Clamp at q_max
    q = 95.0
    q_next = step_queue(q, arrival=20.0, mu=0.0, q_max=q_max)
    print(f"  q=95, arrival=20, mu=0, q_max=100 -> q_next = {q_next:.2f}  (expect 100.00)")
    assert q_next == 100.0, f"FAIL: expected 100.0, got {q_next}"

    # 3b: Never negative
    q = 2.0
    q_next = step_queue(q, arrival=0.0, mu=50.0, q_max=q_max)
    print(f"  q=2, arrival=0, mu=50, q_max=100 -> q_next = {q_next:.2f}  (expect 0.00)")
    assert q_next == 0.0, f"FAIL: expected 0.0, got {q_next}"

    # 3c: Exact zero
    q = 5.0
    q_next = step_queue(q, arrival=1.0, mu=6.0, q_max=q_max)
    print(f"  q=5, arrival=1, mu=6, q_max=100 -> q_next = {q_next:.2f}  (expect 0.00)")
    assert q_next == 0.0, f"FAIL: expected 0.0, got {q_next}"

    print("  ALL CLAMP CHECKS PASS")

    # --- Check 4: Latency ramp-up / ramp-down -----------------------------
    print("\n-- CHECK 4: Latency spike + recovery (ramp arrivals) --\n")
    q = 0.0
    b = 4.0
    k = 1.5
    mu = service_rate(b, k)

    # Arrivals: 20 steps of ramp-up (high), then 20 steps of ramp-down (low)
    arrivals = [10.0] * 20 + [2.0] * 20

    print(f"  {'t':>3}  {'arrival':>8}  {'q':>8}  {'mu':>8}  {'L':>8}")
    print("  " + "-" * 42)
    peak_L = 0.0
    for t, a in enumerate(arrivals):
        L = latency(q, mu)
        if L > peak_L:
            peak_L = L
        q = step_queue(q, a, mu, q_max)
        print(f"  {t:3d}  {a:8.2f}  {q:8.2f}  {mu:8.2f}  {L:8.2f}")

    final_L = latency(q, mu)
    print(f"\n  Peak latency = {peak_L:.2f}  (should be large)")
    print(f"  Final latency = {final_L:.2f}  (should be small / near 0)")
    assert peak_L > 5.0, f"FAIL: peak latency too low: {peak_L}"
    assert final_L < peak_L, f"FAIL: latency did not recover"
    print("  PASS")

    # --- Check 5: Over-budget allocation works without error ---------------
    print("\n-- CHECK 5: Over-budget allocation accepted (no budget check) --\n")
    # b_vr=7, b_embb=8 -> sum=15 > B=10. dynamics must not care.
    mu_vr = service_rate(b_s=7.0, k_s=1.5)
    mu_embb = service_rate(b_s=8.0, k_s=1.0)
    print(f"  service_rate(b=7, k=1.5) = {mu_vr:.2f}  (expect 10.50)")
    print(f"  service_rate(b=8, k=1.0) = {mu_embb:.2f}  (expect 8.00)")
    assert abs(mu_vr - 10.5) < 1e-9
    assert abs(mu_embb - 8.0) < 1e-9

    q_vr = step_queue(5.0, arrival=4.0, mu=mu_vr, q_max=q_max)
    q_embb = step_queue(3.0, arrival=3.0, mu=mu_embb, q_max=q_max)
    print(f"  step_queue(q=5, a=4, mu=10.5) = {q_vr:.2f}  (expect 0.00, drains)")
    print(f"  step_queue(q=3, a=3, mu=8.0) = {q_embb:.2f}  (expect 0.00, drains)")
    assert q_vr == 0.0
    assert q_embb == 0.0

    print("  No errors, no warnings, no budget enforcement. PASS")

    # --- Check 6: Edge cases for service_rate and latency -----------------
    print("\n-- CHECK 6: Edge cases --\n")
    mu_zero = service_rate(b_s=0.0, k_s=1.5)
    print(f"  service_rate(b=0, k=1.5) = {mu_zero:.2f}  (expect 0.00)")
    assert mu_zero == 0.0

    mu_neg = service_rate(b_s=-1.0, k_s=1.5)
    print(f"  service_rate(b=-1, k=1.5) = {mu_neg:.2f}  (expect 0.00)")
    assert mu_neg == 0.0

    L_zero_mu = latency(q=10.0, mu=0.0)
    print(f"  latency(q=10, mu=0) = {L_zero_mu:.2f}  (expect 10000000 = q/eps)")
    assert L_zero_mu > 1e6, f"FAIL: expected large latency, got {L_zero_mu}"

    L_zero_q = latency(q=0.0, mu=5.0)
    print(f"  latency(q=0, mu=5) = {L_zero_q:.4f}  (expect 0.0000)")
    assert L_zero_q == 0.0

    print("  ALL EDGE CASE CHECKS PASS")

    print("\n" + "=" * 70)
    print("PHASE 2 SANITY CHECKS COMPLETE -- ALL PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()
