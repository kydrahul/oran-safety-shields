# Version 1 Research Report — Overshoot Severity, Counterfactual Attribution, and Seed-Level Inference for O-RAN Safety Shields

**Release status:** local Version 1 research-release candidate (not pushed to GitHub, no new paper written).  
**Date:** 2026-12-24  
**Baseline paper:** *Factored vs. Centralised Safety Shields in O-RAN Slicing: A Fairness–Cost Trade-off under Correlated Demand* (MAPCON 2026).  
**Code root:** `D:\mapcon\code`  
**V1 output root:** `D:\mapcon\code\experiments\v1\`

---

## 1. Executive summary

Version 1 adds three analyses to the existing simulator **without changing** the simulator, traffic generator, queue dynamics, fair-comparison greedy proposals, MAC scaling, or any previously reported baseline result:

1. **Overshoot severity** of every budget-violating window, instead of reporting only the binary violation rate.
2. **Paired counterfactual attribution** of original factored-shield violations, using current cross-slice demand and lag-1 cross-slice demand on the identical baseline trajectory.
3. **Seed-level bootstrap confidence intervals** (10,000 resamples, 95% percentile intervals) and reproducibility/provenance reporting.

Key findings:

- **The original paper reproduces exactly.** At \(\rho=0.8\), \(T=200\), \(B=10\), \(\kappa=1.5\), 100 seeds: unshielded violation rate = **22.88%** (95% CI 22.05–23.75%), factored (`per_agent`) = **18.37%** (17.74–19.02%), `joint_qp` = **0.00%**; factored eMBB-worse penalty share = **88.65%** (87.53–89.75%). The original all-window incremental latency +**0.537 ms** (0.518–0.558 ms) matches Table II's +0.54 ms.
- **Violation rates understate severity at high correlation.** At \(\rho=0.8\), violating windows overshoot by a mean of **2.566 PRBs** (25.66% of \(B\), 95% CI 2.515–2.620 PRBs), median **3.206 PRBs**, 95th percentile **4.278 PRBs**, maximum **5.003 PRBs**. The MAC scaling factor has mean **0.808** and median **0.757**. **68.6%** of violating windows overshoot by more than 25% of the budget. At \(\rho=1.0\), median overshoot rises to **4.172 PRBs** (41.7% of \(B\)).
- **Incremental MAC-layer penalties are much larger than the all-window average.** At \(\rho=0.8\), conditional on a violating window, mean incremental latency is **2.761 ms** for VR and **3.088 ms** for eMBB (slice gap **0.327 ms**, 95% CI 0.302–0.352 ms; average across slices **2.925 ms**). This is about **5.4×** the all-window average of 0.537 ms. The paper's 88.6% eMBB-worse figure is therefore an incremental MAC-layer penalty statistic conditional on violations, not an overall latency-fairness statistic; V1 reports both separately.
- **Overshoot severity is strongly non-monotone in \(\rho\)**. Mean overshoot is smallest at \(\rho=0.4\) (1.296 PRBs), rises to 2.566 PRBs at \(\rho=0.8\) and 2.751 PRBs at \(\rho=1.0\). The eMBB-worse share is also non-monotone (82.1% at \(\rho=0\), 42.3% at \(\rho=0.4\), 88.7% at \(\rho=0.8\), 99.4% at \(\rho=1.0\)).
- **Paired counterfactuals show that stale cross-slice information is necessary for every original violation, but fresher cross information is not a monotone fix.** Scenario C (original own \(t-1\), cross \(t-2\)) produces 18.37% violations at \(\rho=0.8\). Scenario B (own \(t-1\), cross \(t-1\)) produces **0 violations** because the two caps sum identically to \(B\) by algebra. Scenario A (own \(t-1\), cross \(t\), an oracle) produces **20.88%** violations at \(\rho=0.8\) (95% CI 20.20–21.59%), *more* than C, and also more at every \(\rho\) in the sweep. Scenario A creates the opposite one-window timestamp mismatch.
- **Attribution at \(\rho=0.8\)**: among the 3,674 original violating windows, **15.9%** (95% CI 14.6–17.3%) are `stale_cross_only` (they disappear under current cross information), **42.5%** (41.1–43.9%) are `own_demand_only` (they persist and residual overshoot under A is at least the original overshoot), and **41.5%** (39.5–43.6%) are `combined` (they persist but current cross information reduces overshoot). Across the sweep, `stale_cross_only` ranges from 11.6% to 24.4%; the majority of original violations persist under the current-cross oracle.
- **Structural zeros must not be read as empirical discoveries.** `joint_qp` has zero budget violations because the optimisation constraint enforces feasibility. Scenario B has zero violations because for two slices the caps sum identically to \(B\). Neither is evidence about empirical robustness.

---

## 2. Frozen baseline and non-modification guarantee

The original modules (`config.py`, `demand.py`, `dynamics.py`, `policy.py`, `shields.py`, `metrics.py`, `experiment.py`, `reproduce.py`, `metrics_ext.py`, `ext_experiment.py`, `projection.py`, `replay.py`) and the original experiment outputs under `code/experiments/results/` were not modified.

V1 is implemented in four additive modules:

| Module | Purpose |
|---|---|
| `code/sim/overshoot.py` | Allocation sum, violation flag, absolute/normalised overshoot, MAC scaling factor, worse-slice tie rule. |
| `code/sim/counterfactual.py` | Factored caps for scenarios C/B/A and the disjoint attribution rule. |
| `code/sim/stats.py` | Seed-level percentile bootstrap for means and pooled ratios. |
| `code/sim/v1_experiment.py` | Per-agent trajectory runner mirroring the original per-agent loop and collecting overshoot/counterfactual records without altering the baseline path. |

Validation (`code/experiments/v1/results/validation_report.json`) passes **25/25 checks**, including:

- `sim.reproduce` still reports `ok: true`;
- the original baseline rerun at \(\rho=0.8\) matches `experiments/results/reproduce_headline.csv` on all 300 seed rows to \(\le 10^{-12}\);
- the V1 per-agent summaries match the untouched original simulator for all 100 seeds at \(\rho=0.4, 0.8, 1.0\) to \(\le 10^{-12}\);
- for seeds 0 and 1 at \(\rho=0.8\), the violating window indices and proposed PRB sums match the original simulator trace;
- every row of `per_agent_violations.csv` satisfies the overshoot/scaling/latency formulas;
- all 18,799 original violating windows are recomputed from stored queue and demand state, yielding the same allocations, zero lag-1 violations, and the same attribution category;
- bootstrap intervals are deterministic and reproduced exactly from raw seed-level data.

---

## 3. Configuration and inference

### 3.1 Locked configuration (`code/experiments/v1/config_v1.json`)

- `n_seeds = 100` (seeds `0..99`), `T = 200` decision windows per seed, \(B = 10\) PRBs, \(L_{\max}=\{\text{vr}:5,\text{embb}:20\}\), queue cap \(q_{\max}=100\).
- Spectral efficiencies \(k=\{\text{vr}:1.5,\text{embb}:1.0\}\) (so \(\kappa = k_{\text{vr}}/k_{\text{embb}} = 1.5\)).
- Traffic: Bernoulli baseline arrivals \(a_{\text{base}}=\{\text{vr}:4.0,\text{embb}:3.0\}\), burst probability 0.15, burst amplitude 6.0, correlation sweep \(\rho\in\{0.0,0.2,0.4,0.6,0.8,1.0\}\). Baseline \(\rho=0.8\).
- MAC: proportional scheduler; all shield conditions receive the same greedy proposal \(b_s^{\text{prop}} = q_s/k_s\) (capped only by the condition's own local caps). Unshielded, factored and Joint-QP therefore share proposals; they differ only in whether/how the proposal is constrained.
- Bootstrap: 10,000 resamples, \(\alpha=0.05\), fixed RNG seed `20261224`, percentile interval.

### 3.2 Seed-level inference

Windows inside a seed are temporally correlated. All intervals therefore resample **seeds as clusters**, not windows:

- Means (e.g. per-seed violation rate, mean latency): percentile bootstrap of the per-seed mean across 100 seeds.
- Pooled ratios (e.g. mean overshoot among violating windows, eMBB-worse share, attribution shares): in each bootstrap replicate, resample the 100 seeds with replacement, sum numerator and denominator over resampled seeds, and recompute the ratio. Point estimates are computed from the observed sample. This keeps event-level weighting while respecting within-seed dependence.

Configuration, runtime, and environment metadata are in `results/config_v1.json`, `run_metadata.json`, and `environment.json`. Recorded runtime was 456.9 s on Windows 11, Python 3.14.0, numpy 2.5.5, pandas 3.1.1, matplotlib 3.11.1, scipy 1.17.0, seaborn 0.13.2, cvxpy 1.9.2, 16 logical CPUs.

---

## 4. Metrics definitions

For a window with pre-MAC proposed allocation \(b\):

\[
S = \sum_s b_s,\qquad
O = \max(S-B,0),\qquad
\tilde O = O/B,\qquad
f = \begin{cases}1, & S\le B\\ B/S, & S>B.\end{cases}
\]

A violation is \(S > B + 10^{-9}\) (matching the original simulator tolerance). Under a violation the simulator's proportional MAC executes \(b^{\text{exec}}_s = f b_s\).

For each slice, service rate is \(\mu_s = b^{\text{exec}}_s / k_s\) (or \(b_s/k_s\) for the ideal), and latency is the Lindley/queue form used by the simulator. The incremental MAC-layer latency is

\[
\Delta L_s = L_s(b^{\text{exec}}) - L_s(b) \quad\text{(steps; }\times 10\text{ ms per step).}
\]

This is the paper's incremental MAC penalty. It is distinct from:

- **overall latency** \(L_s\) itself, including queue backlog and arrivals;
- **average p95 latency** per slice;
- **SLA violation rate**.

V1 reports all of these separately so that incremental fairness claims are not conflated with overall latency fairness.

---

## 5. Results

### 5.1 Baseline reproduction at \(\rho=0.8\) (100 seeds, T=200)

Source: `results/statistical_report.json` (`baseline`), `results/baseline_original_per_seed.csv`, and `figures/fig_baseline_rates_ci.png`.

| Condition | Budget violation rate, % (95% CI) | Mean latency VR, ms | Mean latency eMBB, ms | All-window mean \(\overline{\Delta L}\), ms (95% CI) | eMBB-worse share among violations, % (95% CI) |
|---|---|---|---|---|---|
| Unshielded | **22.88** (22.05–23.75) | 10.840 | 10.840 | 0.890 (0.835–0.949) | not applicable (no ideal/penalty split: all ties) |
| Factored (`per_agent`) | **18.37** (17.74–19.02) | 12.206 | 12.657 | **0.537** (0.518–0.558) | **88.65** (87.53–89.75) |
| Joint-QP | **0.00** (0.00–0.00) | 11.042 | 10.712 | 0.000 | not defined (0 violation events) |

Factored penalty direction event counts at \(\rho=0.8\): eMBB worse 3,257, VR worse 159, tie (within \(10^{-4}\) steps) 258, total 3,674 violating windows.

The factored-shield overall mean latency is ~12.21 ms (VR) vs ~12.66 ms (eMBB), a **0.451 ms** difference, while the incremental MAC penalty conditional on violations averages 3.088 ms for eMBB vs 2.761 ms for VR. These are related but not identical quantities: overall latency includes backlog trajectories, while \(\Delta L\) isolates the extra delay caused by MAC scale-down in a violating window. `joint_qp` also has non-zero overall latency differences (VR 11.04 ms vs eMBB 10.71 ms) even though its incremental MAC penalty is identically zero. This reinforces that “fairness” in the paper is specifically **incremental MAC-layer fairness**, not total latency equality.

### 5.2 Overshoot severity at the primary operating point \(\rho=0.8\)

Source: `results/per_agent_violations.csv` (3,674 rows), `results/per_agent_rho_stats.csv`, figures `fig_overshoot_abs_hist.png`, `fig_overshoot_norm_hist.png`, `fig_mac_scaling_factor_dist.png`, `fig_incremental_latency_dist.png`.

**Point estimates with seed-bootstrap 95% CIs** (`per_agent_rho_stats.csv`):

| Quantity (violating windows, \(\rho=0.8\)) | Point | 95% CI |
|---|---|---|
| Absolute overshoot, PRBs | **2.566** | 2.515–2.620 |
| Normalised overshoot, % of B | **25.66%** | 25.15–26.20% |
| MAC scaling factor \(f\) | **0.808** | 0.804–0.812 |
| Incremental \(\Delta L_{\text{VR}}\), ms | **2.761** | 2.708–2.815 |
| Incremental \(\Delta L_{\text{eMBB}}\), ms | **3.088** | 3.022–3.154 |
| Average \(\frac{1}{2}(\Delta L_{\text{VR}}+\Delta L_{\text{eMBB}})\), ms | **2.925** | 2.866–2.983 |
| Slice gap \(\Delta L_{\text{eMBB}}-\Delta L_{\text{VR}}\), ms | **0.327** | 0.302–0.352 |

**Distributional shape** (raw violating windows; no CIs needed for descriptive quantiles):

| Statistic | Absolute overshoot (PRBs) | Normalised overshoot (% of B) | MAC factor \(f\) | \(\Delta L_{\text{VR}}\) (ms) | \(\Delta L_{\text{eMBB}}\) (ms) |
|---|---|---|---|---|---|
| Mean | 2.566 | 25.7% | 0.808 | 2.761 | 3.088 |
| Median | 3.206 | 32.1% | 0.757 | 3.229 | 3.424 |
| 95th percentile | 4.278 | 42.8% | — | 5.086 | 6.168 |
| Maximum | 5.003 | 50.0% | — | 9.854 | 12.818 |
| Minimum | — | — | 0.667 | — | — |

Tail shares at \(\rho=0.8\): **72.3%** of violating windows exceed 10% of \(B\), **68.6%** exceed 25% of \(B\), and only one window (0.03%) exceeds 50% of \(B\) (maximum normalised 50.03%). The distribution is left-skewed/bimodal: the median overshoot (3.206 PRB) exceeds the mean (2.566 PRB), so the mean understates the typical severe violation. A large majority of violations are not marginal boundary crossings; they are substantial overshoots of roughly a third of the cell budget. Correspondingly, median MAC scaling is 0.757 (roughly a quarter of proposed PRBs removed), and median eMBB incremental latency is 3.42 ms.

All-window vs conditional latency at \(\rho=0.8\) (from `per_agent_rho_stats.csv`):

- **All-window** mean incremental penalty: VR 0.507 ms (0.490–0.525), eMBB 0.567 ms (0.545–0.591), average **0.537 ms** (0.518–0.558). This matches the paper's Table II +0.54 ms.
- **Conditional on violating windows**: VR 2.761 ms, eMBB 3.088 ms, average 2.925 ms. The conditional penalty is ~5.4× the all-window average.

### 5.3 Severity across traffic correlation \(\rho\)

Source: `results/per_agent_rho_stats.csv`, `fig_overshoot_summary_by_rho.png`, `fig_overshoot_distributions_by_rho.png`. All intervals are 95% seed-bootstrap CIs.

| \(\rho\) | Violation rate % [CI] | Violating windows | Mean abs overshoot PRB [CI] | Mean norm overshoot % | Mean \(f\) [CI] | eMBB-worse share % [CI] | Mean \(\Delta L\) avg at violations, ms [CI] | All-window mean \(\Delta L\) ms [CI] |
|---:|---|---:|---|---:|---|---|---|---|
| 0.0 | 16.38 [15.78, 17.00] | 3,275 | 1.000 [0.954, 1.047] | 10.00 | 0.920 [0.916, 0.923] | 82.08 [80.67, 83.41] | 1.181 [1.119, 1.243] | 0.193 [0.180, 0.208] |
| 0.2 | 12.15 [11.65, 12.67] | 2,430 | 1.057 [1.008, 1.106] | 10.57 | 0.913 [0.909, 0.916] | 73.91 [71.97, 75.81] | 1.162 [1.102, 1.225] | 0.141 [0.131, 0.153] |
| 0.4 | 9.38 [8.91, 9.88] | 1,876 | 1.296 [1.248, 1.343] | 12.96 | 0.891 [0.888, 0.895] | 42.27 [39.30, 45.27] | 1.399 [1.340, 1.459] | 0.131 [0.122, 0.142] |
| 0.6 | 16.19 [15.65, 16.75] | 3,238 | 1.779 [1.743, 1.816] | 17.79 | 0.855 [0.852, 0.858] | 37.96 [35.50, 40.47] | 1.909 [1.865, 1.953] | 0.309 [0.296, 0.323] |
| 0.8 | 18.37 [17.74, 19.02] | 3,674 | 2.566 [2.515, 2.620] | 25.66 | 0.808 [0.804, 0.812] | 88.65 [87.53, 89.75] | 2.925 [2.866, 2.983] | 0.537 [0.518, 0.558] |
| 1.0 | 21.53 [20.82, 22.25] | 4,306 | 2.751 [2.698, 2.806] | 27.51 | 0.806 [0.803, 0.810] | 99.37 [99.12, 99.60] | 3.468 [3.393, 3.545] | 0.747 [0.718, 0.777] |

Observations:

1. **Severity is non-monotone.** Both violation rate (minimum 9.38% at \(\rho=0.4\)) and mean overshoot (minimum 1.296 PRB at \(\rho=0.4\)) are non-monotone. At \(\rho=0\) and \(0.2\), violations are frequent but small (mean ~1 PRB, penalty ~1.1–1.2 ms); at \(\rho=0.8\) and \(1.0\), violations are less frequent than at \(\rho=0\) only marginally, but much more severe (2.6–2.8 PRB mean, 2.9–3.5 ms mean penalty).
2. **Typical severity exceeds mean severity at high \(\rho\)** because of a bimodal distribution: at \(\rho=0.8\), median overshoot is 3.206 PRB vs mean 2.566; at \(\rho=1.0\), median is 4.172 PRB (41.7% of B) vs mean 2.751. Tail shares above 25% of \(B\): 68.6% at \(\rho=0.8\), 59.3% at \(\rho=1.0\); above 50% of \(B\): 1 violating window (0.03%) at \(\rho=0.8\) and 1.1% at \(\rho=1.0\). At \(\rho=0.4\), only 6.9% exceed 25% of \(B\).
3. **Incremental MAC fairness direction is non-monotone.** The eMBB-worse share is 82.1% at \(\rho=0\), falls to 42.3% at \(\rho=0.4\) (with a large 43.2% tie fraction), then rises sharply to 88.7% at \(\rho=0.8\) and 99.4% at \(\rho=1.0\). Thus the paper's headline 88.6% at \(\rho=0.8\) is a specific operating point, not a monotone function of correlation.
4. **Per-slice conditional penalties** at \(\rho=0.8\): VR 2.761 ms [2.708–2.815], eMBB 3.088 ms [3.022–3.154]; at \(\rho=1.0\): VR 3.100 ms [3.039–3.164], eMBB 3.837 ms [3.744–3.929]. The slice gap widens with correlation in the high-correlation regime (0.327 ms at \(\rho=0.8\); 0.737 ms at \(\rho=1.0\)).

### 5.4 Seed-level variability

Across all six \(\rho\) values, every one of the 100 seeds incurs violations; there are **no zero-violation seeds** under the factored shield. Minimum/median/maximum violating windows per seed (out of 200) are 22/32/52 at \(\rho=0.0\), 13/24/41 at \(\rho=0.2\), 9/18.5/39 at \(\rho=0.4\), 21/32/54 at \(\rho=0.6\), 24/35/58 at \(\rho=0.8\), and 25/43/66 at \(\rho=1.0\). At \(\rho=0.8\), per-seed mean absolute overshoot ranges from 1.753 to 3.112 PRBs.

### 5.5 Paired counterfactual scenarios

Source: `sim/counterfactual.py`, `results/attribution_scenarios.csv`, `fig_counterfactual_scenario_rates.png`.

All three scenarios are evaluated on the **same** baseline trajectory for each seed/window: same arrivals, same queue states, same greedy \(b_s = q_s/k_s\) proposals before local caps, same MAC scaling and queue evolution for the baseline path. Only the cross-slice demand timestamp in the factored cap changes:

- **C (`lag2_original`)**: own \(d_s(t-1)\), cross \(d_{-s}(t-2)\) — original paper shield.
- **B (`lag1`)**: own \(d_s(t-1)\), cross \(d_{-s}(t-1)\) — matched one-window lag reference.
- **A (`current`, oracle)**: own \(d_s(t-1)\), cross \(d_{-s}(t)\) — current cross demand, not implementable at decision time in the paper's reporting-delay setting.

**Structural algebra (two slices).** Writing \(x_s = d_s(t-1)/k_s\) for own PRB demand and \(y_s\) for the cross PRB demand used in slice \(s\)'s cap, the factored cap is \(C_s = B x_s/(x_s+y_s)\). For two slices, \(C_{\text{vr}}+C_{\text{embb}} > B\) iff the product of the two own PRB demands exceeds the product of the two cross PRB demands (equivalently for equal \(k\) products of demand levels). For scenario B, own and cross demands come from the same time \(t-1\), so the caps sum **identically to \(B\)**; B's zero violation rate is an algebraic identity. For scenario C, every original violation satisfies \(d_{\text{vr}}(t-1)d_{\text{embb}}(t-1) > d_{\text{vr}}(t-2)d_{\text{embb}}(t-2)\) (verified on all 18,799 violating rows), meaning the aggregate own-demand product rose above the two-window-old product. For scenario A, the cap-sum condition is the product at \(t-1\) exceeding the product at \(t\), i.e. a decline in the aggregate demand product; this is the opposite timestamp mismatch relative to the own-demand observation. Actual budget violations are a subset of cap-sum conditions because local greedy proposals are clipped by \(q_s/k_s\), so when queues are small the caps may sum above \(B\) without the actual proposal exceeding \(B\).

| \(\rho\) | C original lag-2 violation rate % | B lag-1 violation rate % | A current-cross violation rate % [95% CI] | A-only rate % (violations absent in C) | Original C violations persisting under A (n) | Original C violations eliminated under A (n) |
|---:|---:|---:|---|---:|---:|---:|
| 0.0 | 16.38 | 0.00 | 17.49 [16.94, 18.07] | 4.83 | 2,532 | 743 |
| 0.2 | 12.15 | 0.00 | 13.39 [12.90, 13.91] | 4.22 | 1,836 | 594 |
| 0.4 | 9.38 | 0.00 | 10.71 [10.18, 11.26] | 2.60 | 1,622 | 254 |
| 0.6 | 16.19 | 0.00 | 17.73 [17.18, 18.32] | 3.43 | 2,862 | 376 |
| 0.8 | 18.37 | 0.00 | 20.88 [20.20, 21.59] | 5.44 | 3,088 | 586 |
| 1.0 | 21.53 | 0.00 | 24.87 [24.15, 25.62] | 7.77 | 3,420 | 886 |

**Key counterfactual findings:**

- Scenario B yields zero violations at every \(\rho\) and every seed, as required by the cap-sum identity. This reproduces the existing symmetric-lag ablation as a structural control.
- Scenario A (current cross demand, stale own demand at \(t-1\)) has a **higher** violation rate than C at every \(\rho\): e.g., 20.88% vs 18.37% at \(\rho=0.8\), 24.87% vs 21.53% at \(\rho=1.0\), and even 17.49% vs 16.38% at \(\rho=0\). Fresher cross-slice demand is not a monotone improvement when the own timestamp remains at \(t-1\); it replaces the lag-2 cross mismatch with an opposite one-window mismatch.
- A-only violations are substantial: at \(\rho=0.8\), 5.44% of all windows are violations under A that were not violations under C (1,087 windows). Replacing C with A does not merely eliminate some violations; it creates more new ones than it eliminates.
- **Stale cross-slice lag is necessary for every original C violation in this two-slice proportional-cap construction**: scenario B has no violations. However, this does not imply that all original violations would be eliminated by moving to current cross demand A, because A is a different mismatched estimator and can itself violate more often.

### 5.6 Attribution of original violations

Source: `sim/counterfactual.py`, `results/attribution_stats.csv`, `fig_attribution_breakdown.png`, `fig_stale_information_contribution.png`.

**Operational definition.** For each original violating window, let \(O_C>0\) be its absolute overshoot under C and \(O_A\ge 0\) be the overshoot of the paired scenario A filled with the same queue allocation and proposals. The categories form a disjoint partition of all windows:

| Category | Rule | Interpretation |
|---|---|---|
| `stale_cross_only` | \(O_C>0,\ O_A=0\) | The violation disappears when current cross-slice demand replaces the lag-2 estimate. |
| `own_demand_only` | \(O_C>0,\ O_A\ge O_C\) | The violation persists under A and residual overshoot is at least the original overshoot. |
| `combined` | \(O_C>0,\ 0<O_A<O_C\) | The violation persists, but current cross information reduces overshoot; both positive residual (\(O_A\)) and positive stale increment (\(O_C-O_A\)) are present. |
| `no_violation` | \(O_C=0\) | Not an original violation. |

This is a **severity-based operational decomposition**, not a claim that a violation has a unique structural cause; binary indicators alone cannot separate “both contribute” from “one dominates.” It is defined symmetrically around paired overshoot magnitudes and is exhaustive and disjoint by construction.

**Attribution shares among original violating windows** (point estimates; 95% seed-bootstrap CIs in parentheses for \(\rho=0.8\); full CIs for all \(\rho\) in `attribution_stats.csv`):

| \(\rho\) | `stale_cross_only` % | `own_demand_only` % | `combined` % | Counts stale / own / combined |
|---:|---:|---:|---:|---|
| 0.0 | 22.7 | 40.8 | 36.5 | 743 / 1,335 / 1,197 |
| 0.2 | 24.4 | 39.3 | 36.3 | 594 / 955 / 881 |
| 0.4 | 13.5 | 56.9 | 29.5 | 254 / 1,068 / 554 |
| 0.6 | 11.6 | 57.6 | 30.8 | 376 / 1,865 / 997 |
| 0.8 | **15.9** (14.6–17.3) | **42.5** (41.1–43.9) | **41.5** (39.5–43.6) | 586 / 1,562 / 1,526 |
| 1.0 | 20.6 | 39.2 | 40.2 | 886 / 1,690 / 1,730 |

**Severity by attributed category at \(\rho=0.8\)** (from `per_agent_violations.csv`):

| Category | n | Mean \(O_C\) (PRB) | Median \(O_C\) (PRB) | Mean \(O_A\) (PRB) | Mean \(O_C-O_A\) (PRB) | eMBB-worse within category (%) |
|---|---:|---:|---:|---:|---:|---:|
| `stale_cross_only` | 586 | 1.376 | 0.554 | 0.000 | +1.376 | 82.8 |
| `own_demand_only` | 1,562 | 2.423 | 3.072 | 3.156 | −0.734 | 88.9 |
| `combined` | 1,526 | 3.170 | 3.473 | 2.515 | +0.655 | 90.6 |

Findings:

- **Stale cross-slice information explains only a minority of original violations at \(\rho=0.8\)**: 15.9% disappear entirely under A. Another 41.5% are partially reduced by A (combined), while 42.5% persist with overshoot at least as large as under C.
- **The largest mean original overshoot occurs in `combined` (3.170 PRB) and the smallest in `stale_cross_only` (1.376 PRB).** Eliminating stale cross information would remove mostly smaller violations; the severe violations are those where own-demand/queue trajectory errors remain important.
- **At \(\rho=0.8\), all three categories are predominantly eMBB-worse** (82.8%, 88.9%, 90.6%), so the incremental MAC fairness bias is not confined to one attribution category.
- **`own_demand_only` does not necessarily mean an upward demand jump.** Under scenario A, the cross timestamp is \(t\) while own is \(t-1\). For two slices, the cap-sum condition under A is a decline in the aggregate demand product from \(t-1\) to \(t\), and actual violations further depend on queue-limited proposals. Thus “own-demand only” labels a residual information-gap/change effect under the current-cross counterfactual; “own-demand jump” is directionally ambiguous and should not be used as a mechanistic label without qualification.
- **Persistent violations under A can have larger overshoot than under C**: in `own_demand_only`, mean \(O_A=3.156\) vs mean \(O_C=2.423\) at \(\rho=0.8\). This is why the category rule uses \(O_A\ge O_C\) rather than the binary persistence alone. The paired current-cross oracle therefore is not a monotone severity improvement either.

---

## 6. Comparison with the original paper and original repo findings

| Claim / quantity | Original paper or baseline | Version 1 result | Assessment |
|---|---|---|---|
| Unshielded violation rate, \(\rho=0.8\) | 22.88% | 22.88% (95% CI 22.05–23.75%) | Exact reproduction; first seed-bootstrap CI reported. |
| Factored violation rate, \(\rho=0.8\) | 18.37% ± 0.65 pp | 18.37% (95% CI 17.74–19.02%; half-width 0.64 pp) | Consistent with paper's CI; sharper interval from seed bootstrap. |
| Factored violation rate, \(\rho=0.4\) | 9.38% | 9.38% (8.91–9.88%) | Exact reproduction. |
| Factored violation rate, \(\rho=1.0\) | 21.53% | 21.53% (20.82–22.25%) | Exact reproduction. |
| Joint-QP violation rate, \(\rho=0.8\) | 0.0% | 0.0% (0–0%) | Guaranteed by feasibility constraint, not empirical robustness. |
| eMBB-worse share at violations, \(\rho=0.8\) | 88.6% | 88.65% (87.53–89.75%) | Exact reproduction; now clearly labeled incremental MAC fairness conditional on violations. |
| All-window incremental latency, \(\rho=0.8\) | +0.54 ms (Table II) | 0.537 ms (0.518–0.558 ms) | Exact match to definition; all-window average. |
| Incremental latency *at violations*, \(\rho=0.8\) | Not separately reported in paper | 2.925 ms average (VR 2.761, eMBB 3.088) | New: conditional penalty is ~5.4× all-window average. |
| Severity at violations | Not quantified previously | Mean 2.566 PRB / 25.7% of B; median 3.206 PRB; 68.6% >25% B | New: violation rate alone understates cost at high \(\rho\). |
| Symmetric lag-1 gives 0% violations | Extended result in repo | 0 violations in all 600 paired seed-rho runs | Reproduced as structural identity, not treated as empirical discovery. |

**What is unchanged:** all baseline simulation numbers, fair-comparison proposal rule, traffic model, queue dynamics, MAC scaling, and the original joint_qp/factored/unshielded results.

**What changes in interpretation:**

1. The factored shield's violation rate should be accompanied by **severity** (overshoot, scaling factor, conditional latency) and **overall vs incremental** latency distinction. The 18.37% rate at \(\rho=0.8\) is composed of many severe windows, not mostly marginal ones.
2. The incremental MAC penalty at violating windows is materially larger than the all-window average in Table II; both are correct for different quantities, and the report should state which is being used.
3. Stale cross-slice lag is **necessary** for the original violations (lag-1 matched caps have zero violations), but simply substituting current cross demand is **not** a remedy: it increases the violation rate at every \(\rho\) tested because of the opposite timestamp mismatch with stale own demand. The attribution analysis shows that only 15.9% of original violations at \(\rho=0.8\) disappear under the current-cross oracle; most persist or are combined effects.
4. The paper's existing symmetric-lag extended ablation is consistent with V1; V1 adds the oracle-A contrast and the severity-based attribution.

---

## 7. Documented inconsistencies and interpretation caveats (not silently corrected)

1. **`metrics.RunMetrics.record_step` docstring vs call site.** The docstring describes `b` as the executed allocation and `q` as the post-update queue, but the experiment loop passes the pre-MAC proposed allocation `b` (needed so budget violations are measured against the proposal before scaling) and the pre-update queue `q`. This is a documentation/semantic mismatch only; the original behaviour is preserved and the V1 trace module mirrors the call exactly.
2. **All-window vs conditional incremental latency.** The paper's Table II +0.54 ms is the all-window average; the conditional penalty at violating windows is 2.925 ms at \(\rho=0.8\). Calling the conditional penalty “the paper's ΔL” would be misleading; both definitions are now reported explicitly.
3. **Own-demand label direction.** `own_demand_only` is defined via paired overshoot \(O_A \ge O_C > 0\), not via an asserted upward jump in own demand. For two slices, the scenario-A cap-sum condition corresponds to a decline in the aggregate own-demand product from \(t-1\) to \(t\), and actual proposal violations depend on queue clipping. The label means “the residual violation persists under the current-cross oracle with residual overshoot at least as large,” with own-demand information asymmetry as the operational interpretation.
4. **Startup history convention.** At \(t=0,1\), `d_prev` and `d_prev2` are initialized to the baseline demand vector `a_base`; V1 paired counterfactuals use the same initialization as the original loop. This boundary convention affects only the first two windows and is preserved unchanged. The original `per_agent_experiment` demand-history shift is matched exactly.
5. **Scenario A is not implementable.** At a decision time where own demand \(d_s(t-1)\) is observed but the latest common cross-slice report is older, current cross demand \(d_{-s}(t)\) is informational only. Scenario A is an oracle diagnostic, not a proposed deployable shield. Scenario B is a matched-lag structural control; whether it is implementable depends on the E2 reporting architecture, which the simulation does not model.
6. **Attribution rule is an explicit operational choice.** Binary violation indicators cannot uniquely identify “own-demand only” vs “combined”; the severity-split rule is therefore explicitly defined so results are reproducible. Different rules (e.g. using normalised overshoot or a threshold margin) could shift shares between `own_demand_only` and `combined`. The data include, for every violating window, \(O_C\), \(O_A\), and the stale increment so readers can reclassify.
7. **`joint_qp` zero violations and scenario-B zero violations are structural.** Joint-QP enforces \(\sum b \le B\) in its optimisation and cleans numerical solver tolerance by exact rescaling; scenario B caps sum identically to \(B\). Neither should be presented as an empirical discovery about heuristic robustness.
8. **Overall latency is not incremental fairness.** Factored shields have slightly higher overall mean latency for eMBB than VR (and `joint_qp` has a non-zero overall mean latency difference), while incremental MAC penalty is zero for `joint_qp` and 88.65% eMBB-worse for factored at \(\rho=0.8\). Any fairness statement must specify which metric and which conditioning set.
9. **Implementation bug caught and fixed during V1 development.** The first draft of the additive V1 trace runner did not accumulate `metrics.exec_sum` for resource utilization/wastage, causing a validation mismatch against the original simulator on those two derived fields. It was fixed before the final run; validation now confirms all common summary fields match the original simulator to \(\le 10^{-12}\). The original simulator itself was not changed.

---

## 8. Reproducibility

### 8.1 Exact commands

From `D:\mapcon` in PowerShell (paths in scripts resolve relative to file location, so running from `D:\mapcon\code` with `python experiments\v1\...` also works):

```powershell
cd D:\mapcon
python -m pip install -r code\requirements.txt
python code\experiments\v1\run_v1.py
python code\experiments\v1\build_v1_figures.py
python code\experiments\v1\validate_v1.py
```

Optional original baseline-only reproduction (from `code\`):

```powershell
cd D:\mapcon\code
python -m sim.reproduce
```

Expected final validation line: `Validation: 25/25 checks passed` and exit code 0. Expected outputs and counts: 300 baseline episode rows, 600 V1 per-seed rows, 18,799 violating-window rows, 10 readable figures, `validation_report.json` with `"ok": true`.

All randomness is seeded: simulation seeds `0..99` via `np.random.default_rng` in the original way; bootstrap RNG seed `20261224`; cvxpy/OSQP used by original `joint_qp` baseline. Rerunning the V1 pipeline on the same environment reproduces the CSVs/JSONs bit-for-bit for the simulation and bootstrap outputs.

### 8.2 Datasets and result files (`code/experiments/v1/results/`)

| File | Rows/size | Contents |
|---|---|---|
| `baseline_original_per_seed.csv` | 300 rows | Original simulator at \(\rho=0.8\) for unshielded, joint_qp, per_agent; one row per condition/seed, all original summary fields. |
| `per_agent_per_seed.csv` | 600 rows | V1 factored summaries for 6 \(\rho\) values × 100 seeds: original summary fields plus overshoot sums, per-slice/all-window incremental latency, p95, latency gap, scenario counts, attribution counts. |
| `per_agent_violations.csv` | 18,799 rows | One row per original violating window: condition, rho, seed, window, B, proposed allocations, allocated PRBs, absolute/normalised overshoot, MAC factor, incremental latency per slice/steps/ms, worse slice, queue/demand history, paired A/B/C outcomes and attribution category, stale increment. |
| `per_agent_rho_stats.csv` | 6 rows | Point estimates and 95% CIs per rho for violation rate, overshoot severity, MAC scaling, incremental latency (violations and all windows), fairness fractions, overall latency/p95/SLA, scenario rates, attribution shares. |
| `attribution_scenarios.csv` | 18 rows | Tidy three-scenario violation rates and CIs per rho. |
| `attribution_stats.csv` | 18 rows | Tidy three-category attribution counts and shares with CIs per rho. |
| `statistical_report.json` | structured | Full nested statistics, baseline CIs, paper-comparison checks, configuration. |
| `validation_report.json` | structured | 25 validation checks with detailed diffs; `ok: true`. |
| `environment.json` | structured | Python/platform/hardware/package versions. |
| `run_metadata.json` | structured | Config path, runtime, episode/row counts, output list, timestamps. |
| `run_log.txt`, `validation_log.txt` | text | Console logs of the final run and validation. |

### 8.3 Plots (`code/experiments/v1/figures/`, all generated from the above outputs)

| Figure | What it shows | Source data |
|---|---|---|
| `fig_baseline_rates_ci.png` | Baseline violation rates at \(\rho=0.8\) for unshielded/factored/joint_qp with 95% seed CIs; Joint-QP structural zero annotated. | `statistical_report.json` baseline entries |
| `fig_overshoot_abs_hist.png` | Histogram of absolute PRB overshoot at \(\rho=0.8\) with mean, median, p95, max. | `per_agent_violations.csv` |
| `fig_overshoot_norm_hist.png` | Histogram of normalised overshoot (% of B) at \(\rho=0.8\). | `per_agent_violations.csv` |
| `fig_mac_scaling_factor_dist.png` | Distribution of MAC scaling factor \(f\) at violating windows (\(\rho=0.8\)). | `per_agent_violations.csv` |
| `fig_incremental_latency_dist.png` | Overlaid VR/eMBB incremental latency \(\Delta L\) distributions at \(\rho=0.8\). | `per_agent_violations.csv` |
| `fig_overshoot_summary_by_rho.png` | Four-panel summary across \(\rho\): mean abs/norm overshoot, mean \(f\), per-slice conditional \(\Delta L\), with 95% CIs. | `per_agent_rho_stats.csv` |
| `fig_overshoot_distributions_by_rho.png` | Boxplots across \(\rho\): abs/norm overshoot, \(f\), eMBB conditional latency. | `per_agent_violations.csv` |
| `fig_counterfactual_scenario_rates.png` | Paired violation rates for C (lag-2), B (lag-1 structural zero), A (current-cross oracle) across \(\rho\) with 95% CIs. | `attribution_scenarios.csv` |
| `fig_attribution_breakdown.png` | Attribution shares among original violating windows at \(\rho=0.8\) (with CIs/counts) and stacked breakdown across \(\rho\). | `attribution_stats.csv` |
| `fig_stale_information_contribution.png` | Decomposition of original violation rate into eliminated-under-A and persisting-under-A parts, plus A current-cross rate, A-only rate, B rate; and mean original overshoot by attribution category at \(\rho=0.8\). | `per_agent_rho_stats.csv`, `per_agent_violations.csv` |

---

## 9. Limitations and scope for research review

1. **Simulation scope.** Results are for two slices (`vr`, `embb`), Bernoulli bursty arrivals with the paper's parameters, a proportional MAC scheduler, \(B=10\) abstract PRBs, \(k_{\text{vr}}/k_{\text{embb}}=1.5\), and one-window own / two-window cross reporting lag. The V1 findings characterize this model; they do not establish quantitative magnitudes for other slice counts, schedulers, traffic models, or real E2 delays.
2. **Scenarios B and A are reference constructions, not deployable policies.** B assumes matched own/cross lag-1 demand, an algebraic control; A assumes current cross-slice demand, an oracle not available at decision time. Their rates should be read as diagnostic bounds/counterfactuals, not as achievable shield performance.
3. **Attribution is operational and severity-based.** The disjoint categories depend on the paired overshoot split rule (\(O_A=0\), \(O_A\ge O_C\), \(0<O_A<O_C\)). It does not identify a unique causal mechanism, and other thresholds could move events between categories. All event-level \(O_C,O_A\), and increments are released for reanalysis.
4. **Conditional-on-violation composition.** Overshoot and incremental latency statistics are conditional on a window violating under C. As \(\rho\) changes, the set/composition of violating windows changes (selection effect), so cross-\(\rho\) severity comparisons describe the realized violating-window population, not a fixed-window causal effect of \(\rho\).
5. **Bootstrap uncertainty.** Seed-level bootstrap accounts for within-seed correlation and between-seed variation over 100 seeds; it does not account for simulator-model uncertainty or parameter uncertainty (e.g. \(B\), \(k\), burst probability), which would require a separate sensitivity analysis.
6. **Incremental vs overall fairness.** The 88.65% eMBB-worse figure is incremental MAC-layer fairness conditional on budget violations. Overall mean/p95 latency and SLA misses show much smaller differences (at \(\rho=0.8\), mean 12.21 vs 12.66 ms; p95 2.017 vs 2.190 steps; average SLA miss rate ~0%). Claims about “fairness” must state which metric is meant.
7. **Structural zeros.** Joint-QP's 0% violation rate and scenario B's 0% are guaranteed by constraints/algebra, not empirical robustness; they are reported as structural controls, not as discoveries.
8. **No real O-RAN testbed.** All evidence is from the Python simulator; wall-clock joint-QP runtime was not re-measured in V1, and no E2 interface telemetry is used.

---

## 10. Suggested takeaways for research review

- The original paper's headline baseline numbers are reproducible and statistically precise under seed-level inference; no baseline result changed.
- The factored shield's cost at high correlation is more severe than the violation rate alone suggests: at \(\rho=0.8\), 68.6% of violating windows overshoot by >25% of the budget, with median overshoot 32.1% of \(B\) and conditional eMBB incremental latency 3.09 ms.
- Stale two-window cross-demand is a necessary condition for the original violations in this two-slice construction, but replacing it with current cross demand while own demand remains stale is not a fix; it shifts the mismatch and increases violations. A matched-lag design or centralised projection is the structural alternative, with the caveat that Joint-QP's safety guarantee is by constraint.
- Most original violations at \(\rho=0.8\) are not solely eliminated by the current-cross oracle: 42.5% persist with residual overshoot at least as large and 41.5% are combined stale/current effects; only 15.9% are stale-cross-only.
- Future work worth considering: deployable intermediate estimators (e.g., the existing delay-aware/uptrend/consensus caps in `policy.py`), multi-slice and multi-scheduler replication, sensitivity to \(B\) and \(\kappa\), and real E2-delay traces; none were changed or benchmarked in this release.
