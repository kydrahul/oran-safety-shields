// Version 1 figure gallery metadata (version 1 release, frozen baseline).
// Shared by the Extended analysis page and the landing page's Selected Results.

export interface V1Figure {
  id: string;
  index: string;
  group: string;
  title: string;
  src: string;
  w: number;
  h: number;
  wide: boolean;
  caption: string;
  explain: string;
  config: string;
  details: string[];
}

export const v1Figs: V1Figure[] = [
  {
    id: 'v1-fig-1',
    index: 'V1.1',
    group: 'Baseline reproduction',
    title: 'Baseline budget violation rates with seed-level intervals',
    src: '/assets/v1/figures/fig_baseline_rates_ci.png',
    w: 1259,
    h: 718,
    wide: false,
    caption:
      'Budget violation rates at ρ = 0.8 for the unshielded, factored and Joint-QP conditions, with 95% seed-bootstrap confidence intervals.',
    explain:
      'Unshielded 22.88% [22.05, 23.75], factored 18.37% [17.74, 19.02], Joint-QP 0.00% by constraint. The factored shield removes 4.51 percentage points relative to the unshielded proposal, but almost one window in five still breaches the budget.',
    config: 'B = 10 · T = 200 · ρ = 0.8 · 100 seeds · 10,000 bootstrap resamples',
    details: [
      '<strong>Metric.</strong> Budget violation rate = fraction of the 20,000 condition–seed–window decisions (100 seeds × 200 windows) with Σ b_s &gt; B + 10⁻⁹.',
      '<strong>Interval.</strong> 95% percentile interval from 10,000 resamples of the 100 per-seed violation rates with replacement; RNG seed 20261224.',
      '<strong>Joint-QP.</strong> Zero is enforced by Σ b_s ≤ B in the projection and exact rescaling after numerical tolerance cleanup; no confidence interval is needed.',
      '<strong>Source.</strong> per_agent_per_seed.csv, baseline_original_per_seed.csv, statistical_report.json.',
    ],
  },
  {
    id: 'v1-fig-2',
    index: 'V1.2',
    group: 'Severity at ρ = 0.8',
    title: 'Absolute PRB overshoot at violating windows',
    src: '/assets/v1/figures/fig_overshoot_abs_hist.png',
    w: 1397,
    h: 740,
    wide: false,
    caption:
      'Distribution of absolute overshoot S − B (PRBs) over the 3,674 factored violating windows at ρ = 0.8. Dashed line: mean 2.57 PRB; solid line: median 3.21 PRB.',
    explain:
      'The distribution is bimodal. A small cluster of marginal breaches sits near 0–1 PRB, while the bulk of violations overshoot by 3–4 PRBs. The mean (2.566) understates the typical violation because the median is 3.206 PRBs, 32.1% of the budget. The 95th percentile is 4.278 PRBs and the maximum is 5.003.',
    config: 'ρ = 0.8 · factored shield · 3,674 violating windows · 100 seeds',
    details: [
      '<strong>Definition.</strong> Absolute overshoot O = max(S − B, 0), where S = Σ_s b_s is the total proposed allocation before MAC execution; B = 10 PRBs.',
      '<strong>Tail shares.</strong> 72.3% of violating windows exceed 10% of B (2,656 windows); 68.6% exceed 25% of B (2,520); only 1 window (0.03%) exceeds 50% of B.',
      '<strong>Why bimodal.</strong> The two clusters reflect different burst regimes and queue states; they are not an artefact of a threshold because every positive O above numerical tolerance is included.',
      '<strong>Source.</strong> per_agent_violations.csv (18,799 rows filtered to ρ = 0.8 and condition per_agent), per_agent_rho_stats.csv.',
    ],
  },
  {
    id: 'v1-fig-3',
    index: 'V1.3',
    group: 'Severity at ρ = 0.8',
    title: 'Normalised overshoot as a share of cell budget',
    src: '/assets/v1/figures/fig_overshoot_norm_hist.png',
    w: 1298,
    h: 740,
    wide: false,
    caption:
      'Distribution of normalised overshoot (S − B)/B as a percentage of the cell budget at ρ = 0.8. Mean 25.7%, median 32.1%.',
    explain:
      'Normalising by B shows that most violations consume 30–36% more PRBs than the cell can execute. The mean is 25.66% [25.15, 26.20], the median 32.1%, the 95th percentile 42.8%, and the maximum 50.03%.',
    config: 'ρ = 0.8 · factored shield · B = 10 PRBs · 3,674 violating windows',
    details: [
      '<strong>Definition.</strong> Normalised overshoot Õ = O / B, expressed in percent. It equals the absolute overshoot in PRBs divided by 10.',
      '<strong>Interval.</strong> Mean 25.66% with 95% seed-bootstrap CI [25.15, 26.20]% from per_agent_rho_stats.csv. Quantiles are descriptive over the pooled violating windows.',
      '<strong>Tail.</strong> A single window reaches 50.03% overshoot (5.003 PRBs).',
      '<strong>Source.</strong> per_agent_violations.csv, per_agent_rho_stats.csv.',
    ],
  },
  {
    id: 'v1-fig-4',
    index: 'V1.4',
    group: 'Severity at ρ = 0.8',
    title: 'Proportional MAC scaling factor during violations',
    src: '/assets/v1/figures/fig_mac_scaling_factor_dist.png',
    w: 1298,
    h: 738,
    wide: false,
    caption:
      'Distribution of the proportional MAC scaling factor f = B / Σ b_s over violating windows at ρ = 0.8. Mean f = 0.808; median f = 0.757; f = 1 means no scale-down.',
    explain:
      'The MAC factor records how much of the proposed allocation survives execution. A factor of 0.757 at the median means roughly a quarter of proposed PRBs are removed. The mass concentrates near 0.70–0.78, with a smaller second mode close to 1 for near-marginal breaches.',
    config: 'ρ = 0.8 · factored shield · adjusted for violations only',
    details: [
      '<strong>Definition.</strong> When S &gt; B, the simulator executes b_s^exec = f · b_s with f = B / S; when S ≤ B, f = 1.',
      '<strong>Summary.</strong> Mean f = 0.808 [0.804, 0.812]; median 0.757; minimum 0.667; 95th percentile 0.990. The minimum implies a scale-down of one third of proposed PRBs in the worst window.',
      '<strong>Not a latency metric.</strong> f is the same for every slice in a window; the latency consequence differs by slice and is shown in V1.5.',
      '<strong>Source.</strong> per_agent_violations.csv; scale factor formula checked by validation.</',
    ],
  },
  {
    id: 'v1-fig-5',
    index: 'V1.5',
    group: 'Severity at ρ = 0.8',
    title: 'Incremental MAC-layer latency penalty by slice',
    src: '/assets/v1/figures/fig_incremental_latency_dist.png',
    w: 1338,
    h: 759,
    wide: false,
    caption:
      'Overlaid distributions of incremental MAC-layer latency ΔL_s (ms) for VR and eMBB across violating windows at ρ = 0.8 (n = 3,674).',
    explain:
      'The eMBB distribution (red) sits to the right of VR (blue): mean 3.088 ms versus 2.761 ms, median 3.424 ms versus 3.229 ms. eMBB is worse in 3,257 of 3,674 violations (88.65%). Both distributions are bimodal, like overshoot.',
    config: 'ρ = 0.8 · κ = 1.5 · Δ = 10 ms/step · 3,674 violating windows',
    details: [
      '<strong>Definition.</strong> ΔL_s = L_s(f · b) − L_s(b) = (q_s / (k_s b_s)) · (1/f − 1) steps, multiplied by Δ = 10 ms per step.',
      '<strong>Quantiles.</strong> VR mean 2.761 ms, median 3.229, 95th percentile 5.086, max 9.854. eMBB mean 3.088 ms, median 3.424, 95th percentile 6.168, max 12.818.',
      '<strong>Event counts.</strong> eMBB worse 3,257; VR worse 159; tie within 10⁻⁴ steps 258.',
      '<strong>Conditional quantity.</strong> These means are over violating windows only; the all-window mean is 0.537 ms (VR 0.507, eMBB 0.567).',
      '<strong>Source.</strong> per_agent_violations.csv, per_agent_rho_stats.csv.',
    ],
  },
  {
    id: 'v1-fig-6',
    index: 'V1.6',
    group: 'Across correlation',
    title: 'Overshoot severity across the correlation sweep',
    src: '/assets/v1/figures/fig_overshoot_summary_by_rho.png',
    w: 1619,
    h: 1261,
    wide: false,
    caption:
      'Four-panel summary across ρ ∈ {0.0, 0.2, 0.4, 0.6, 0.8, 1.0}: mean absolute overshoot, mean normalised overshoot, mean MAC scale factor f, and mean incremental latency at violations for VR and eMBB (95% seed-bootstrap CI).',
    explain:
      'Severity is strongly non-monotone. Mean overshoot is lowest at ρ = 0.4 (1.296 PRBs) and rises to 2.566 PRBs at ρ = 0.8 and 2.751 PRBs at ρ = 1.0. Mean f falls from 0.920 at ρ = 0 to 0.806 at ρ = 1.0. Conditional penalties follow the same shape and diverge by slice at high ρ.',
    config: 'ρ ∈ {0, 0.2, 0.4, 0.6, 0.8, 1.0} · 100 seeds each · 18,799 violating windows pooled',
    details: [
      '<strong>Panel 1.</strong> Mean absolute overshoot (PRBs): 1.000, 1.057, 1.296, 1.779, 2.566, 2.751 at ρ = 0.0 … 1.0.',
      '<strong>Panel 2.</strong> Mean normalised overshoot: 10.00%, 10.57%, 12.96%, 17.79%, 25.66%, 27.51%.',
      '<strong>Panel 3.</strong> Mean MAC scaling factor f: 0.920, 0.913, 0.891, 0.855, 0.808, 0.806.',
      '<strong>Panel 4.</strong> Mean ΔL at violations (ms): VR 1.079, 1.109, 1.350, 1.855, 2.761, 3.100; eMBB 1.282, 1.215, 1.449, 1.963, 3.088, 3.837.',
      '<strong>Inference.</strong> Error bars are 95% percentile intervals from 10,000 seed-level bootstrap resamples; ratio statistics resample seeds and recompute the pooled ratio.',
      '<strong>Source.</strong> per_agent_rho_stats.csv; figure generated by build_v1_figures.py.',
    ],
  },
  {
    id: 'v1-fig-7',
    index: 'V1.7',
    group: 'Across correlation',
    title: 'Distribution of overshoot and latency across correlation',
    src: '/assets/v1/figures/fig_overshoot_distributions_by_rho.png',
    w: 1619,
    h: 1261,
    wide: false,
    caption:
      'Box plots across ρ for violating windows only: absolute overshoot, normalised overshoot, MAC scaling factor f, and eMBB incremental latency ΔL_eMBB (ms).',
    explain:
      'At high correlation the boxes move up and the upper tails stretch. At ρ = 0.8 the median overshoot is 3.206 PRBs and at ρ = 1.0 it is 4.172 PRBs (41.7% of B). Median eMBB incremental latency reaches about 5 ms at ρ = 1.0, with individual penalties above 12 ms at ρ = 0.8.',
    config: 'Violating windows at each ρ · 100 seeds · box = IQR, whiskers = 1.5 × IQR',
    details: [
      '<strong>Conditioning.</strong> Each box uses only the violating windows at that ρ; the number of windows ranges from 1,876 (ρ = 0.4) to 4,306 (ρ = 1.0).',
      '<strong>Shape.</strong> Low correlation produces many small violations (median f near 0.955 at ρ = 0); high correlation produces fewer but much larger ones (median f near 0.705 at ρ = 1.0).',
      '<strong>Tail shares above 25% of B.</strong> 6.9% at ρ = 0.4, 59.3% at ρ = 1.0, versus 68.6% at ρ = 0.8; above 50% of B: 0.03% at ρ = 0.8 and 1.1% at ρ = 1.0.',
      '<strong>Source.</strong> per_agent_violations.csv grouped by ρ; per_agent_rho_stats.csv for summary values.',
    ],
  },
  {
    id: 'v1-fig-8',
    index: 'V1.8',
    group: 'Paired counterfactuals',
    title: 'Paired counterfactual violation rates across correlation',
    src: '/assets/v1/figures/fig_counterfactual_scenario_rates.png',
    w: 1339,
    h: 779,
    wide: false,
    caption:
      'Violation rates for scenarios C (original lag-2 cross), B (matched lag-1 cross) and A (current cross, oracle), evaluated on the same baseline trajectories at each ρ. 95% seed-bootstrap CI.',
    explain:
      'B is zero at every ρ by algebra. A is above C at every ρ: 20.88% versus 18.37% at ρ = 0.8, and 24.87% versus 21.53% at ρ = 1.0. Fresher cross-slice demand with a stale own-demand timestamp makes the budget overrun more frequent, not less.',
    config: 'Paired trajectories · 600 seed–ρ runs · ρ sweep · 95% CI',
    details: [
      '<strong>Scenario C.</strong> Own demand at t−1, cross demand at t−2, the paper’s factored cap.',
      '<strong>Scenario B.</strong> Own at t−1, cross at t−1. With two slices the two caps sum identically to B, so violations are zero at every ρ and seed.',
      '<strong>Scenario A.</strong> Own at t−1, cross at t. Not implementable at decision time in the reporting-delay setting; used as a diagnostic oracle.',
      '<strong>Reading A.</strong> A creates its own opposite one-window mismatch. A-only violations (present under A, absent under C) are 5.44% of all windows at ρ = 0.8, compared with 2.93% of windows eliminated (586 of 20,000).',
      '<strong>Source.</strong> attribution_scenarios.csv; per_agent_rho_stats.csv.',
    ],
  },
  {
    id: 'v1-fig-9',
    index: 'V1.9',
    group: 'Attribution',
    title: 'Attribution of original violations across categories and correlation',
    src: '/assets/v1/figures/fig_attribution_breakdown.png',
    w: 1970,
    h: 825,
    wide: true,
    caption:
      'Left: share of original lag-2 violating windows in each attribution category at ρ = 0.8 with 95% seed-bootstrap CI. Right: category shares across the full correlation sweep.',
    explain:
      'At ρ = 0.8, 15.9% of original violations disappear under the current-cross oracle (stale cross-slice only), 42.5% persist with residual overshoot at least as large (own-demand residual), and 41.5% persist with reduced overshoot (combined). The stale-only share ranges from 11.6% to 24.4% across ρ; the majority of violations persist at every correlation level.',
    config: '3,674 original violating windows at ρ = 0.8 · 18,799 across sweep · paired A/B/C overshoots',
    details: [
      '<strong>Rule at ρ = 0.8.</strong> O_C &gt; 0 and O_A = 0 → stale cross-slice only; O_C &gt; 0 and O_A ≥ O_C → own-demand residual; O_C &gt; 0 and 0 &lt; O_A &lt; O_C → combined.',
      '<strong>Counts at ρ = 0.8.</strong> 586 stale-only, 1,562 own-demand residual, 1,526 combined (total 3,674).',
      '<strong>Across ρ (stale / own / combined, %).</strong> 22.7 / 40.8 / 36.5 at 0.0; 24.4 / 39.3 / 36.3 at 0.2; 13.5 / 56.9 / 29.5 at 0.4; 11.6 / 57.6 / 30.8 at 0.6; 15.9 / 42.5 / 41.5 at 0.8; 20.6 / 39.2 / 40.2 at 1.0.',
      '<strong>Inference.</strong> Shares are pooled ratios over violating windows; intervals resample the 100 seeds and recompute numerator and denominator.',
      '<strong>Source.</strong> attribution_stats.csv, per_agent_violations.csv.',
    ],
  },
  {
    id: 'v1-fig-10',
    index: 'V1.10',
    group: 'Attribution',
    title: 'How stale information contributes to violations and their severity',
    src: '/assets/v1/figures/fig_stale_information_contribution.png',
    w: 2019,
    h: 845,
    wide: true,
    caption:
      'Left: decomposition of budget violation rates across ρ into lag-2 violations eliminated or persisting under current cross demand, with A-only and total-A series overlaid. Right: mean absolute overshoot at ρ = 0.8 by attributed category, with 95% seed-bootstrap CI.',
    explain:
      'At every ρ, scenario A creates more new violations than it removes: at ρ = 0.8 the purple A-only series is at 5.44% while the eliminated share is 2.93% (15.9% of the 18.37% original rate). The right panel shows that stale cross-slice information is not the only cause: violations that persist (own-demand residual, 2.423 PRBs; combined, 3.170 PRBs) are far larger than those that disappear (1.376 PRBs).',
    config: 'Left: ρ sweep, 100 seeds each. Right: ρ = 0.8, 3,674 violating windows. 95% CI.',
    details: [
      '<strong>Left panel series.</strong> Blue bars = original lag-2 violations eliminated by current cross demand; orange bars = original lag-2 violations persisting; purple dashed line = violations present under A but absent under C; purple solid line = total A violations; green = B (zero by construction).',
      '<strong>Right panel.</strong> Mean original overshoot O_C at ρ = 0.8 with 95% seed-bootstrap error bars: stale-only 1.376 PRBs, own-demand residual 2.423, combined 3.170. Categories are ordered by operational rule, not by causal uniqueness.',
      '<strong>Takeaway.</strong> Even a perfect current-cross oracle leaves the majority of original violations in place, and the largest overshoots are in the combined and own-demand-residual groups.',
      '<strong>Source.</strong> per_agent_violations.csv, attribution_stats.csv, attribution_scenarios.csv.',
    ],
  },
];
