# O-RAN Safety Shields

Code and research website for the IEEE MAPCON 2026 paper:

**Factored vs. Centralised Safety Shields in O-RAN Slicing: A Fairness–Cost Trade-off under Correlated Demand**

Rahul Barma, Palak Vastrakar, and Dr. Punya P. Paltani  
IIIT Naya Raipur, Raipur, India

- Research website: <https://kydrahul.github.io/oran-safety-shields/>
- Paper PDF: <https://kydrahul.github.io/oran-safety-shields/assets/docs/main.pdf>
- Paper: presented at IEEE MAPCON 2026 (IIM Nagpur, 14–18 December 2026), paper m36783.

## Overview

This project studies budget enforcement in O-RAN network slicing. Two slices, virtual reality (VR) and enhanced Mobile Broadband (eMBB), share one cell resource budget of 10 Physical Resource Blocks (PRBs) per 10 ms window. Each slice's control application (xApp) sends a greedy PRB request based on its queue backlog and spectral efficiency.

Three conditions are compared on the same requests from the same simulation trajectories:

- **Unshielded:** requests go directly to the MAC scheduler. If the combined request exceeds the budget, the scheduler scales the allocation down proportionally.
- **Factored:** each slice applies a local cap using its own demand from the previous window (lag 1) and the other slice's demand from two windows earlier (lag 2). The caps are computed independently, so their sum can still exceed the shared budget. Any over-budget allocation is then scaled by the MAC scheduler.
- **Joint-QP:** a central optimisation projects the combined allocation onto the feasible set `sum(b_s) <= B` before the MAC executes it.

## Main findings at rho = 0.8

- **Budget violations:** Factored violates the PRB budget in **18.37%** of windows (95% CI [17.74, 19.02]), compared with **22.88%** [22.05, 23.75] for Unshielded and **0.00%** for Joint-QP. Joint-QP's 0.00% is a structural zero: its constraint enforces feasibility before execution, so it is not an empirical estimate.
- **Latency penalty:** during the 3,674 Factored violating windows, eMBB incurs the larger incremental MAC latency in 3,257 windows (**88.65%**, 95% CI [87.53, 89.75]). Mean incremental MAC latency is 3.088 ms for eMBB versus 2.761 ms for VR. This is the extra latency caused by MAC scaling at violating windows, not overall waiting time, throughput, or SLA fairness.
- **Overshoot:** at violating windows, the mean over-budget request is 2.566 PRBs (about 25.66% of the 10 PRB budget) at rho = 0.8, compared with 1.000 PRB at rho = 0 and 2.751 PRBs at rho = 1.0.
- **Correlation sweep:** the Factored violation rate is non-monotone in traffic correlation rho: 16.38% at rho = 0, 9.38% at rho = 0.4, 18.37% at rho = 0.8, and 21.53% at rho = 1.0.

These results use one fixed two-slice simulation configuration: synthetic correlated bursts, B = 10 PRBs, spectral-efficiency ratio kappa = 1.5, 100 seeds, 200 windows per seed, and a proportional MAC scheduler. They do not establish a general deployment guarantee or a universal fairness rule.

## Version 1 analyses

Version 1 adds three analyses on the same baseline simulator without changing the traffic generator, queue equations, requests, or original paper results:

1. Overshoot severity at every violating window.
2. Paired counterfactual attribution of Factored violations using current or lag-1 cross-slice demand.
3. Seed-level bootstrap confidence intervals.

Version 1 is an extension of the paper, not part of the accepted MAPCON paper. Its report is at [`code/experiments/v1/REPORT.md`](code/experiments/v1/REPORT.md), and its figures and data are under `code/experiments/v1/`.

## Repository layout

```text
code/
  sim/                  Baseline simulator and Version 1 analysis modules
  experiments/          Experiment scripts, recorded results, and summaries
  experiments/v1/       Version 1 report, scripts, results, and figures
website/                Static two-page research site (Overview and Method & Evidence)
website/public/         Hosted paper PDF, figures, and recorded data assets
.github/workflows/      GitHub Pages deployment
```

The website is a build-time rendered static site with local fonts, figures, and data. Its two pages are:

- `/` — overview of the RAN and O-RAN background, the three enforcement mechanisms, key findings, and three evidence graphs.
- `/methodology/` — system model and equations, experimental design, derivations, baseline table, paper figures, scope limits, and future directions.

## Publication status

The paper was presented at IEEE MAPCON 2026. The IEEE proceedings are not yet published, so citation details and BibTeX will be added after publication.
