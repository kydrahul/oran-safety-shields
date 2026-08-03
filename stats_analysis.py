import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint
from dataclasses import replace

from config import get_default_config
from experiment import run_experiment
import k_consensus_sweep

def cliffs_delta(lst1, lst2):
    """Calculate Cliff's Delta effect size."""
    m, n = len(lst1), len(lst2)
    dominations = 0
    for x in lst1:
        for y in lst2:
            if x > y:
                dominations += 1
            elif x < y:
                dominations -= 1
    return dominations / (m * n)

def wilson_ci(count, nobs):
    lower, upper = proportion_confint(count, nobs, method='wilson')
    return lower, upper

def compute_primary_claims():
    print("=== Re-running data for primary claims ===")
    cfg = get_default_config()
    n_seeds = 100
    
    # 1. rho=0.8 vs rho=0 (per_agent)
    df_rho0 = run_experiment(replace(cfg, rho=0.0), [("per_agent", 0.0)], n_seeds=n_seeds)
    df_rho8 = run_experiment(replace(cfg, rho=0.8), [("per_agent", 0.8)], n_seeds=n_seeds)
    
    # 2. EWMA(alpha=0.3) vs independent (per_agent) at rho=0.8
    cfg_a = replace(cfg, ewma_alpha=0.3, rho=0.8)
    df_ewma = run_experiment(cfg_a, [("per_agent_ewma", 0.8)], n_seeds=n_seeds)
    
    # 4. Consensus N=50 vs independent N=50
    k_dict_50 = {f"slice_{i}": 1.0 for i in range(50)}
    a_base_50 = {f"slice_{i}": 7.0/50 for i in range(50)}
    L_max_50 = {f"slice_{i}": 10.0 for i in range(50)}
    cfg_50 = replace(cfg, k=k_dict_50, a_base=a_base_50, L_max=L_max_50, rho=0.8)
    
    print("Running N=50 independent...")
    df_ind_50 = run_experiment(cfg_50, [("per_agent", 0.8)], n_seeds=n_seeds)
    
    print("Running N=2 consensus K=1...")
    rows_c2 = []
    for seed in range(n_seeds):
        m = k_consensus_sweep.run_consensus_episode(replace(cfg, rho=0.8), 1, np.random.default_rng(seed), list(cfg.k.keys()))
        rows_c2.append(m.summary())
    df_c2 = pd.DataFrame(rows_c2)
    
    print("Running N=50 consensus K=1...")
    rows_c50 = []
    for seed in range(n_seeds):
        m = k_consensus_sweep.run_consensus_episode(cfg_50, 1, np.random.default_rng(seed), list(cfg_50.k.keys()))
        rows_c50.append(m.summary())
    df_c50 = pd.DataFrame(rows_c50)
    
    print("Running Joint-QP N=2...")
    df_qp = run_experiment(replace(cfg, rho=0.8), [("joint_qp", 0.8)], n_seeds=n_seeds)
    
    # --- Statistical Testing ---
    tests = []
    p_values = []
    
    # Test 1: rho=0.8 vs rho=0 violations
    v8 = df_rho8['budget_viol_rate']
    v0 = df_rho0['budget_viol_rate']
    s, p = wilcoxon(v8, v0, alternative='greater')
    tests.append(("rho=0.8 > rho=0 (viol)", s, p))
    p_values.append(p)
    
    # Test 2: EWMA vs independent violations
    ve = df_ewma['budget_viol_rate']
    s, p = wilcoxon(ve, v8, alternative='less')
    tests.append(("EWMA < indep (viol)", s, p))
    p_values.append(p)
    
    # Test 3: Consensus N=2 vs independent N=2 violations
    vc2 = df_c2['budget_viol_rate']
    s, p = wilcoxon(vc2, v8, alternative='greater')
    tests.append(("Consensus N=2 > indep N=2 (viol)", s, p))
    p_values.append(p)
    
    # Test 4: Consensus N=50 vs independent N=50 violations
    vc50 = df_c50['budget_viol_rate']
    v50 = df_ind_50['budget_viol_rate']
    s, p = wilcoxon(vc50, v50, alternative='greater')
    tests.append(("Consensus N=50 > indep N=50 (viol)", s, p))
    p_values.append(p)
    
    # Test 5: Latency eMBB: per-agent vs joint_qp
    l_pa = df_rho8['mean_latency_embb']
    l_qp = df_qp['mean_latency_embb']
    s, p = wilcoxon(l_pa, l_qp, alternative='greater')
    tests.append(("Latency eMBB: per-agent > Joint-QP", s, p))
    p_values.append(p)
    
    # Multiple comparisons correction (Holm)
    reject, pvals_corrected, _, _ = multipletests(p_values, alpha=0.05, method='holm')
    
    print("\n=== Table II: Statistical Validation ===")
    print(f"{'Claim':<40} {'Wilcoxon W':<12} {'Raw p':<10} {'Holm p':<10} {'Reject Null?'}")
    for i, t in enumerate(tests):
        print(f"{t[0]:<40} {t[1]:<12.1f} {t[2]:<10.3e} {pvals_corrected[i]:<10.3e} {reject[i]}")
        
    print("\n=== Wilson CIs for Violation Percentages ===")
    def print_ci(name, rate_series, T=200):
        nobs = len(rate_series) * T
        count = int(np.round((rate_series * T).sum()))
        l, u = wilson_ci(count, nobs)
        mean_pct = rate_series.mean() * 100
        print(f"{name:<20}: {mean_pct:5.1f}% [CI: {l*100:5.1f}% - {u*100:5.1f}%]")

    print_ci("Indep rho=0.0", df_rho0['budget_viol_rate'])
    print_ci("Indep rho=0.8", df_rho8['budget_viol_rate'])
    print_ci("EWMA alpha=0.3", df_ewma['budget_viol_rate'])
    print_ci("Consensus N=2", df_c2['budget_viol_rate'])
    print_ci("Consensus N=50", df_c50['budget_viol_rate'])
    
    print("\n=== Latency Effect Size (Cliff's Delta) ===")
    delta = cliffs_delta(l_pa, l_qp)
    print(f"Cliff's Delta for eMBB latency (per-agent vs Joint-QP): {delta:.3f}")

if __name__ == "__main__":
    compute_primary_claims()
