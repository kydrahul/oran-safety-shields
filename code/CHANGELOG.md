# Changelog — Version 1 public research release

## Version 1.0 — 2026-12-24

### Scope and preservation

- Original MAPCON 2026 baseline simulator, configuration defaults, traffic generator, queue equations, fair-comparison proposal rule and original results under `experiments/results/` were left unchanged.
- Baseline reproduction (`python -m sim.reproduce`) still passes all six paper checks.
- Version 1 analyses are additive and isolated under `sim/overshoot.py`, `sim/counterfactual.py`, `sim/stats.py`, `sim/v1_experiment.py`, and `experiments/v1/`.
- No GitHub update was performed; this is a local Version 1 release preparation.

### Added: overshoot severity analysis

- `sim/overshoot.py`: violation-metric helpers for aggregate proposed PRBs `sum(b_s)`, absolute overshoot `sum(b_s) - B`, normalised overshoot `(sum(b_s) - B)/B`, MAC scaling factor `f = B / sum(b_s)`, and incremental latency penalty `Delta L_s = L_s(scaled) - L_s(ideal)`.
- Per-window raw records for every original violating window in `experiments/v1/results/per_agent_violations.csv` (rho, seed, window, allocations, overshoots, scaling factor, per-slice incremental latency, queue/demand state).
- Per-seed raw results in `per_agent_per_seed.csv` across rho = 0.0, 0.2, 0.4, 0.6, 0.8, 1.0 (100 seeds each, T=200).

### Added: paired counterfactual attribution

- `sim/counterfactual.py`: factored caps under three cross-slice information scenarios on the identical baseline trajectory (same arrivals, queues, own demand, greedy `q_s/k_s` proposals and seed):
  - C: original cross lag-2 (`d_{-s}(t-2)`)
  - B: cross lag-1 (`d_{-s}(t-1)`)
  - A: current cross (`d_{-s}(t)`, oracle)
- Explicit disjoint attribution procedure for original lag-2 violations using paired overshoot magnitudes: `stale_cross_only`, `own_demand_only`, `combined`, plus `no_violation` for non-violating windows.
- Scenario comparison and attribution tables (`attribution_scenarios.csv`, `attribution_stats.csv`) and plots.

### Added: seed-level statistical confidence

- `sim/stats.py`: seed-level percentile bootstrap CIs (default 10,000 resamples, alpha=0.05, fixed bootstrap seed 20261224). Ratio metrics (conditional mean overshoot, pooled eMBB-worse share, cause shares) resample seeds as clusters.
- Reports distinguish:
  - incremental MAC-layer fairness at violation windows (eMBB/VR/tie event fractions, mean per-slice `Delta L_s`), and
  - overall latency metrics (mean and p95 latency per slice, latency gap, SLA miss rate), which are not the same as incremental MAC fairness.
- `experiments/v1/results/statistical_report.json` and `per_agent_rho_stats.csv` contain point estimates and 95% CIs.

### Added: figures, report, validation, reproducibility

- Ten figures generated from actual simulation outputs by `experiments/v1/build_v1_figures.py`.
- `experiments/v1/config_v1.json`: locked V1 experiment configuration.
- `experiments/v1/validate_v1.py`: automated validation (baseline reproduction, exact V1-vs-original simulator equivalence, trace-level comparison, paired counterfactual recomputation, metric identities, statistical point/CI recomputation, CSV schemas, figure readability). Writes `results/validation_report.json`.
- `experiments/v1/REPORT.md`: research report with methods, findings, comparison with the original paper, documented inconsistencies, limitations and exact commands.
- `code/README.md`, `code/requirements.txt`: installation and execution instructions.

### Final run and validation record

- Final run: 100 seeds × 6 rho values = 600 V1 per-agent episodes plus 300 original baseline episodes at rho=0.8; 18,799 violating-window rows; runtime 456.9 s on Windows 11 / Python 3.14.0 (versions in `experiments/v1/results/environment.json`).
- Validation: **25/25 checks passed** (`experiments/v1/results/validation_report.json`, `ok: true`), including baseline reproduction match (300 rows, max abs diff ≤ 1e-12), V1-vs-original per-agent equivalence for all seeds at rho=0.4/0.8/1.0 (max abs diff ≤ 1e-12), trace-level matching, paired counterfactual recomputation, perturbation/metric identities, bootstrap recomputation, CSV schemas and all 10 figures.
- Headline V1 outputs: rho=0.8 factored violation rate 18.37% (95% CI 17.74–19.02%); mean absolute overshoot 2.566 PRB (25.66% of B); mean MAC scaling 0.808; conditional average incremental latency 2.925 ms (VR 2.761, eMBB 3.088); attribution stale-cross-only 15.9%, own-demand-residual 42.5%, combined 41.5%; current-cross oracle violation rate 20.88% vs original 18.37%; lag-1 0%.

### Documented inconsistencies (not silently changed)

- `metrics.RunMetrics.record_step` docstrings describe `b` as the executed allocation and `q` as the post-update queue, but the experiment loop passes the pre-MAC proposed allocation `b` (so violations are counted pre-MAC, as intended by the paper) and the pre-update queue `q`. Documentation mismatch only; baseline behaviour preserved.
- Naively replacing lag-2 cross demand with "current" cross demand while keeping own demand at `t-1` is not guaranteed to reduce violations: it creates an opposite one-window timestamp mismatch. The lag-1 scenario matches own and cross timestamps and gives zero violations by construction for two slices. Reported as a finding of the paired counterfactual analysis, not a simulator bug.
- The paper's Table II incremental latency (ms) corresponds to the all-window average incremental penalty; conditional penalties at violating windows are larger (2.925 ms average at rho=0.8). V1 reports both definitions explicitly.
- The original per-agent cap uses baseline arrivals as initialization for pre-sample demand history (`t-2` at `t=0,1`). Counterfactuals reuse the same initialization for paired evaluation; this boundary convention is documented in the report.
- The "own demand" attribution label is directionally ambiguous: `own_demand_only` is defined by paired overshoot (`O_C > 0`, `O_A >= O_C`), not by an asserted upward jump. For two slices, the scenario-A cap-sum condition corresponds to a decline in the aggregate own-demand product from `t-1` to `t`; actual proposal violations are further limited by greedy `q/k` queue clipping.
- Scenario A (current cross demand with stale own demand) is an oracle diagnostic, not implementable at decision time. Scenario B is a matched-lag structural control, not necessarily a deployable policy under the paper's reporting delay.
- During V1 development, the first draft of the additive trace runner omitted accumulation of `metrics.exec_sum`, causing a mismatch in `resource_utilization`/`resource_wastage` only. This was fixed in `sim/v1_experiment.py` and verified; no original simulator file was modified.

## Unreleased / future work

- The Version 1 report does not write a new paper; findings are provided for research review.
