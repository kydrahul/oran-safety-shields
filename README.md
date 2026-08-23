# O-RAN Safety Shields: Factored vs. Centralised

**IEEE MAPCON 2026** — Simulation codebase for the paper  
*"Factored vs. Centralised Safety Shields in O-RAN Slicing: A Fairness-Cost Trade-off under Correlated Demand"*

**Authors:** Rahul Barma · Palak Vastrakar · Punya P. Paltani  
**Institution:** IIIT Naya Raipur, Raipur, India

---

## What This Is

A Python simulation comparing two PRB (Physical Resource Block) safety-shielding strategies for O-RAN network slicing:

- **Factored (Per-Agent):** Each slice agent manages its own budget cap using stale cross-slice demand estimates (lag-1 own, lag-2 cross). Cheap to deploy but causes budget violations under correlated traffic.
- **Joint-QP:** A centralised shield solves a Quadratic Program to find the nearest jointly-feasible allocation in one shot. Zero violations at ~4 ms runtime.

The codebase models queueing dynamics via Lindley's recursion, generates correlated bursty traffic, and sweeps over correlation strength (ρ) and spectral-efficiency ratio (κ) to characterise the fairness cost of decentralised shielding.

---

## Repository Structure

```
mapcon/
│
├── config.py                    # SimConfig dataclass — all hyperparameters in one place
├── demand.py                    # Traffic demand generators (Bernoulli, Pareto, MMPP)
├── dynamics.py                  # Lindley recursion queue evolution (clamped)
├── shields.py                   # Factored shield + Joint-QP shield implementations
├── policy.py                    # Greedy xApp allocation policies
├── metrics.py                   # Budget violation rate, latency, asymmetry metrics
├── experiment.py                # run_experiment() and run_rho_sweep() orchestrators
│
├── run.py                       # ← Main entry point: runs all experiments + saves results
├── k_sensitivity_sweep.py       # Sweeps κ values for latency asymmetry analysis
│
├── plot.py                      # All paper figures (main bar chart, ρ sweep, etc.)
├── plot_k_sweep.py              # κ-sweep figure
├── plot_traffic_robustness.py   # Traffic robustness figure (Bernoulli/Pareto/MMPP)
│
├── figures/                     # Generated figures (PNG + PDF, committed)
│   ├── main_grouped_bar.png     # Fig 1: Violation rates + latency by condition
│   ├── rho_sweep.png            # Fig 2: Violation rate vs correlation ρ
│   ├── k_sweep.png              # Fig 3: eMBB-worse fraction vs κ
│   └── traffic_robustness.png   # Fig 4: Robustness across traffic models
│
├── results/                     # Simulation CSVs (committed for reproducibility)
│   ├── main_experiment.csv      # Primary results: ρ=0.0 and ρ=0.8
│   ├── rho_sweep.csv            # ρ sweep (0.0 → 1.0, per_agent condition)
│   ├── k_sensitivity_sweep.csv  # κ sweep (0.67 → 2.0)
│   ├── k_pooled_analysis.csv    # Pooled eMBB-worse fractions per κ
│   ├── k_sensitivity_summary.csv
│   ├── k2_trace_debug.csv       # Per-window trace at κ=2.0
│   ├── mmpp_trace.csv           # MMPP traffic condition results
│   └── pareto_trace.csv         # Pareto traffic condition results
│
├── paper/
│   └── benchmark_qp_runtime.py  # Benchmarks QP solver runtime (produces Table II runtime row)
│
├── tests/                       # Sanity checks per development phase
│   ├── test_phase1_sanity.py
│   ├── test_phase2_sanity.py
│   └── ... (phase 3–7 + EWMA + diagnose)
│
├── requirements.txt             # Python dependencies
└── .gitignore
```

> **Note:** The LaTeX source (`paper/main.tex`) and compiled PDFs are excluded from this repo and kept local.

---

## Quickstart

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run all experiments and regenerate figures

```bash
python run.py --seeds 100
```

This runs the full experiment grid, writes CSVs to `results/`, and regenerates all figures in `figures/`.

### 3. Run κ sensitivity sweep

```bash
python k_sensitivity_sweep.py
```

### 4. Benchmark QP solver runtime

```bash
python paper/benchmark_qp_runtime.py
```

### 5. Run tests

```bash
pytest tests/
```

---

## Key Parameters (`config.py`)

| Parameter | Default | Description |
|---|---|---|
| `B` | `10` | Total PRB budget |
| `T` | `200` | Simulation windows per run |
| `a_VR` | `4.0` | VR baseline arrival rate |
| `a_eMBB` | `3.0` | eMBB baseline arrival rate |
| `burst_amp` | `6.0` | Burst amplitude (PRBs) |
| `p_burst` | `0.15` | Burst occurrence probability |
| `rho` | `0.8` | Inter-slice traffic correlation (primary) |
| `n_seeds` | `100` | Random seeds per condition |
| `kappa` | `1.5` | Spectral-efficiency ratio k_VR / k_eMBB |

---

## Simulation Conditions

| Condition key | Description |
|---|---|
| `greedy_shield` | Unconstrained baseline — each slice requests full budget B |
| `per_agent` | Factored shield with asymmetric lag-1 / lag-2 demand estimates |
| `joint_qp` | Centralised Joint-QP shield (CVXPY + OSQP solver) |
