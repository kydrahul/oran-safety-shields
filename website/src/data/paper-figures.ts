// Original paper figures (IEEE MAPCON 2026, paper m36783), reproduced unchanged.
// Shared by the Results Explorer and the landing page's Selected Results section.

export interface PaperFigure {
  id: string;
  index: string;
  title: string;
  src: string;
  w: number;
  h: number;
  wide: boolean;
  tall?: boolean;
  caption: string;
  explain: string;
  details: string[];
}

export const paperFigs: PaperFigure[] = [
  {
    id: 'fig-1',
    index: 'Fig. 1',
    title: 'Budget violations and latency across shielding conditions',
    src: '/assets/paper/fig1.png',
    w: 2664,
    h: 1351,
    wide: true,
    caption:
      'Top: global budget violation rate. Bottom: mean latency for VR (hatched) and eMBB (solid), comparing Uncorrelated and Correlated traffic across four conditions.',
    explain:
      'In the Correlated panel (\u03c1 = 0.8), Joint-QP reaches 0.00% violations, the factored shield sits at 18.37%, the unshielded greedy proposal at 22.88%, and a full-budget greedy manager at 49.83%. The image itself plots both the uncorrelated and correlated regimes, although the published caption references \u03c1 = 0.8 only.',
    details: [
      '<strong>Caption–content note.</strong> The paper caption reads “at \u03c1 = 0.8”, while the embedded figure compares Uncorrelated and Correlated panels. The image is reproduced unchanged; the \u03c1 = 0.8 numbers are the Correlated panel.',
      '<strong>Conditions.</strong> Unshielded (q/k), Greedy (Full Budget), Factored (Per-Agent), Joint-QP. All except Greedy (Full Budget) receive the same proposal q_s/k_s; the full-budget manager requests B per slice before local caps.',
      '<strong>Lower panel.</strong> Mean latency in decision steps (multiply by \u0394 = 10 ms for milliseconds); VR is hatched, eMBB is solid; error bars are 95% confidence intervals.',
      '<strong>Source.</strong> Paper Figure 1 / fig1.png; baseline values also reproduced in V1 statistical_report.json.',
    ],
  },
  {
    id: 'fig-2',
    index: 'Fig. 2',
    title: 'The factored violation rate is non-monotone in correlation',
    src: '/assets/paper/fig2.png',
    w: 1495,
    h: 991,
    wide: false,
    caption:
      'Budget violation rate versus traffic correlation \u03c1 for the factored shield and Joint-QP.',
    explain:
      'Factored violations fall from 16.38% at \u03c1 = 0 to a minimum of 9.38% at \u03c1 = 0.4, then climb sharply to 21.53% at \u03c1 = 1.0. Joint-QP remains flat at 0.00% across the sweep.',
    details: [
      '<strong>Sweep.</strong> \u03c1 \u2208 {0.0, 0.2, 0.4, 0.6, 0.8, 1.0}; 100 seeds, T = 200 windows, B = 10 PRBs.',
      '<strong>Factored rates.</strong> 16.38, 12.15, 9.38, 16.19, 18.37 and 21.53 (%) at \u03c1 = 0.0, 0.2, 0.4, 0.6, 0.8 and 1.0. Version 1 reproduces each value exactly.',
      '<strong>Reading the dip.</strong> The paper attributes the \u03c1 = 0.4 minimum to partial synchronisation occasionally aligning stale cross-slice estimates with actual demand. Near \u03c1 = 1.0, simultaneous bursts overwhelm the local caps.',
      '<strong>Joint-QP.</strong> 0.00% at every \u03c1 because feasibility is enforced by the optimisation, not observed after execution.',
    ],
  },
  {
    id: 'fig-3',
    index: 'Fig. 3',
    title: 'Penalty direction follows the spectral-efficiency ratio',
    src: '/assets/paper/fig3.png',
    w: 1379,
    h: 958,
    wide: false,
    caption:
      'Share of violation events in which eMBB is penalised more than VR, as a function of the spectral-efficiency ratio \u03ba = k_S/k_S\u2032.',
    explain:
      'At \u03ba = 0.67, eMBB is worse in only 23.1% of events (VR is worse in 76.9%). The share crosses 50% once \u03ba \u2265 1, reaching 88.6% at \u03ba = 1.5, then falls to 54.4% at \u03ba = 2.0. Joint-QP produces zero incremental penalty at every \u03ba.',
    details: [
      '<strong>Sweep.</strong> \u03ba \u2208 {0.67, 1.00, 1.20, 1.50, 2.00}; 100 seeds; penalty events pooled over violating windows.',
      '<strong>Reported shares.</strong> eMBB-worse: 23.1% (\u03ba = 0.67), 83.3% (1.00), 87.7% (1.20), 88.6% (1.50), 54.4% (2.00). The dashed line marks equal penalty at 50%.',
      '<strong>Why \u03ba = 1.0 is not 50/50.</strong> Baseline arrival load is asymmetric (a_VR = 4.0 > a_eMBB = 3.0). The sign condition depends jointly on \u03ba and relative queued or arrival load.',
      '<strong>Why \u03ba = 2.0 falls back.</strong> During violations the paper reports cap utilisation of 81.5% for VR versus 98.5% for eMBB, distributing contention more evenly. Direction still satisfies the sign condition; magnitude is non-monotone.',
      '<strong>Joint-QP.</strong> 0% eMBB-worse events at all tested \u03ba.',
    ],
  },
  {
    id: 'fig-4',
    index: 'Fig. 4',
    title: 'Violations and directional bias persist across traffic models',
    src: '/assets/paper/fig4.png',
    w: 1516,
    h: 1402,
    wide: true,
    tall: true,
    caption:
      'Top: budget violation rates for factored and Joint-QP under Bernoulli, Pareto and MMPP traffic. Bottom: penalty direction among factored violation events.',
    explain:
      'Factored violations are 18.4% under Bernoulli, 27.0% under Pareto and 24.5% under MMPP traffic; Joint-QP stays at 0.0% in all three. Among factored violations, eMBB remains the worse-penalised slice in 88.6%, 86.7% and 71.6% of events respectively.',
    details: [
      '<strong>Top panel.</strong> Factored violation rates: Bernoulli 18.4%, Pareto 27.0%, MMPP 24.5%. Joint-QP: 0.0% for each (teal labels at the baseline).',
      '<strong>Bottom panel.</strong> eMBB-worse / VR-worse / equal penalty (%): Bernoulli 88.6 / 4.3 / 7.0; Pareto 86.7 / 5.5 / 7.8; MMPP 71.6 / 21.7 / 6.7.',
      '<strong>Design.</strong> The Bernoulli burst process is replaced by heavy-tailed Pareto and Markov-modulated Poisson process (MMPP) traffic, while the shields and greedy proposal rule stay unchanged.',
      '<strong>Reading.</strong> Sign of the eMBB penalty at \u03ba = 1.5 is preserved across all three families; its magnitude varies with the burst process.',
    ],
  },
];
