# Extended experiment results

All runs use the vendored simulator in `code/sim/`, the paper fair-comparison rule
(same greedy `q/k` proposals), and seeds 0..99 unless noted. Headline
reproduction: factored 18.37% at rho=0.8, Joint-QP 0%, pooled eMBB-worse 88.65%.

## E1. Time-varying cross-slice lag

Own-slice lag stays 1 window. Cross-slice lag varies.

| Cap design | Factored violations | eMBB-worse pooled | Joint-QP violations |
|---|---|---|---|
| Symmetric lag-1 | 0.00% | 0.0% | 0.00% |
| Paper lag-2 | 18.37% | 88.6% | 0.00% |
| Cross lag uniform on {1,2,3} | 14.06% | 66.5% | 0.00% |
| Two-state cross lag {2,3} | 18.39% | 86.9% | 0.00% |

Information asymmetry still produces violations when lag is not frozen. Mixing in
occasional lag-1 cross estimates lowers the rate, but does not remove it.
Joint-QP stays at 0% in every lag mode.

## E2. Tail latency and SLA misses

SLA caps used here: VR 2 steps (20 ms), eMBB 5 steps (50 ms). The paper caps
(5 and 20 steps) almost never bind, so they are not reused.

Default load, rho=0.8, kappa=1.5:

| Condition | Violations | Mean L VR / eMBB | p95 VR / eMBB | SLA miss avg |
|---|---|---|---|---|
| Unshielded | 22.88% | 1.084 / 1.084 | 1.506 / 1.506 | 0.33% |
| Factored | 18.37% | 1.221 / 1.266 | 2.017 / 2.190 | 2.73% |
| Joint-QP | 0.00% | 1.100 / 1.071 | 1.633 / 1.430 | 0.16% |

The tighter VR cap already moves: factored VR SLA misses are 5.43%, versus 0.33%
for Joint-QP. Factored eMBB p95 is 2.19 steps (21.9 ms) versus 1.43 steps for Joint-QP.

Busy cell, offered load scaled by 1.35 with `q_max` scaled the same way:

| Condition | Violations | eMBB-worse | SLA miss avg |
|---|---|---|---|
| Unshielded | 76.65% | 0.0%* | 28.4% |
| Factored | 45.70% | 99.1% | 71.1% |
| Joint-QP | 0.00% | 0.0% | 22.7% |

\* Unshielded incremental eMBB-worse is 0 by the paper definition when both slices
are scaled identically and loads stay comparable; the busy-cell SLA ranking is
the informative fairness result here. Joint-QP remains budget-safe, and it also
has the lowest SLA miss rate, but it does not drive SLA misses to zero once the
cell is busy.

## E3. B=50 integer PRBs and trace audit

WiNTECH twinning data: about 450 GB, PRB counters logged every 250 ms. Not mapped
onto 10 ms windows.

Madrid LTE GitLab file `downlink_I2650_s.csv`: irregular `tbs_sum` samples, median
gap about 1 s, no slice labels. Not a 10 ms slice trace.

Primary B=50 run: synthetic paper traffic scaled by 5, integer PRB grants,
100 seeds.

| Condition | Violations | eMBB-worse pooled | SLA miss avg |
|---|---|---|---|
| Unshielded | 21.93% | 44.9% | 0.31% |
| Factored | 17.27% | 80.3% | 2.30% |
| Joint-QP | 0.00% | 0.0% | 0.45% |

Integer grants make the unshielded penalty fraction non-zero, unlike the
continuous B=10 model. The factored shield still concentrates the penalty on
eMBB, and Joint-QP still holds the budget.

Coarse Madrid envelope: 1-second resampled cell TBS, busiest 200 s, split 4:3,
one deterministic replay, control interval stretched to 1 s.

| Condition | Violations | eMBB-worse pooled | SLA miss avg |
|---|---|---|---|
| Unshielded | 17.5% | 54.3% | 9.0% |
| Factored | 11.0% | 90.9% | 10.8% |
| Joint-QP | 0.0% | 0.0% | 9.5% |

This envelope is not evidence at the paper's 10 ms timescale. It is reported
only as a coarse check that a real cell-load trace can still produce factored
violations and an eMBB-heavy penalty after an explicit 4:3 slice split.

## E4. Delay-aware factored caps

Same conference grid, paper lag-2 information, 100 seeds. Local rules use only
the stale samples already held by each slice.

| Design | Violations | eMBB-worse | Utilisation | SLA miss avg |
|---|---|---|---|---|
| Paper factored | 18.37% | 88.6% | 71.2% | 2.73% |
| Linear trend | 26.34% | 55.5% | 71.2% | 8.77% |
| Upward trend | 20.51% | 84.1% | 71.1% | 9.44% |
| Peak-hold | 16.21% | 76.6% | 71.1% | 8.41% |
| Mild margin (0.9) | 13.53% | 92.3% | 71.2% | 4.97% |
| Burst margin (6.0) | 0.11% | 22.7% | 58.3% | 91.74% |
| Factored + joint repair | 0.00% | 0.0% | 71.2% | 3.28% |
| Joint-QP | 0.00% | 0.0% | 71.2% | 0.16% |

No local delay rule improves both violations and SLA misses relative to the
paper cap. The burst margin nearly restores the budget and starves the cell.
The joint repair fires in 18.59% of windows and holds 0% violations, but its
SLA miss rate is 3.28%, above Joint-QP at 0.16%.
