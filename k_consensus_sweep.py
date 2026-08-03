import os
import pandas as pd
import numpy as np
from dataclasses import replace

from config import get_default_config, SimConfig
from demand import make_arrival_sequence
from policy import greedy_manager
from metrics import RunMetrics

def consensus_k_step(queues, d_ewma_prev, k, B, K):
    slices = list(queues.keys())
    
    if K == 0:
        b = {}
        for s in slices:
            greedy_req = queues[s] / k[s] if k[s] > 0 else 0.0
            b[s] = min(greedy_req, B)
        return b
        
    # Initial broadcast is ewma demand
    b_proposed = {}
    for s in slices:
        greedy_req = queues[s] / k[s] if k[s] > 0 else 0.0
        other_ewma = sum(d_ewma_prev[j] / k[j] if k[j] > 0 else 0.0 for j in slices if j != s)
        cap = max(0.0, B - other_ewma)
        b_proposed[s] = min(greedy_req, cap)
        
    # K steps of Jacobi updates
    for step in range(1, K):
        b_next = {}
        for s in slices:
            greedy_req = queues[s] / k[s] if k[s] > 0 else 0.0
            other_b = sum(b_proposed[j] for j in slices if j != s)
            cap = max(0.0, B - other_b)
            b_next[s] = min(greedy_req, cap)
        b_proposed = b_next
        
    return b_proposed

def run_consensus_episode(cfg: SimConfig, K: int, rng: np.random.Generator, slices: list[str]):
    T = cfg.T
    B = cfg.B
    arrivals = make_arrival_sequence(
        T=T, a_base=cfg.a_base, burst_prob=cfg.burst_prob,
        burst_amp=cfg.burst_amp, rho=cfg.rho, rng=rng,
    )
    queues = {s: 0.0 for s in slices}
    d_ewma = dict(cfg.a_base)
    d_ewma_prev = dict(cfg.a_base)
    metrics = RunMetrics(slice_keys=slices)
    
    for t in range(T):
        # Shield logic
        b = consensus_k_step(queues, d_ewma_prev, cfg.k, B, K)
        
        # Scale down
        b_sum = sum(b.values())
        if b_sum <= B + 1e-9:
            b_exec = dict(b)
        else:
            b_exec = {s: b[s] * (B / b_sum) for s in b}
            
        # Queues update
        L = {}
        mu = {}
        for s in slices:
            q_in = arrivals[s][t]
            mu[s] = b_exec[s] * cfg.k[s]
            
            q_out = min(queues[s] + q_in, mu[s])
            queues[s] = queues[s] + q_in - q_out
            if q_out > 0:
                L[s] = (queues[s] + q_out) / q_out
            else:
                L[s] = 0.0
                
        # Metrics
        metrics.record_step(
            t=t, b=b, q=queues, L=L, mu=mu,
            L_max=cfg.L_max, B=B, shield_info={}, L_ideal=None
        )
        
        d_ewma_prev = dict(d_ewma)
        alpha = cfg.ewma_alpha
        for s in slices:
            d_ewma[s] = alpha * arrivals[s][t] + (1 - alpha) * d_ewma[s]
            
    return metrics

def run_consensus_k_sweep():
    print("=== Consensus K Sweep ===")
    cfg = get_default_config()
    cfg = replace(cfg, rho=0.8)
    
    # Evaluate at N=2, 10, 50
    N_list = [2, 10, 50]
    K_list = [0, 1, 2, 3]
    n_seeds = 100
    
    all_rows = []
    
    for N in N_list:
        # Create N slices based on the logic in previous n_slice sweeps
        k_dict = {}
        a_base_dict = {}
        L_max_dict = {}
        for i in range(N):
            s_name = f"slice_{i}"
            k_dict[s_name] = 1.0
            a_base_dict[s_name] = 7.0 / N
            L_max_dict[s_name] = 10.0
            
        cfg_N = replace(cfg, k=k_dict, a_base=a_base_dict, L_max=L_max_dict)
        
        for K in K_list:
            print(f"Running N={N}, K={K}")
            for seed in range(n_seeds):
                rng = np.random.default_rng(seed)
                metrics = run_consensus_episode(cfg_N, K, rng, list(k_dict.keys()))
                summary = metrics.summary()
                
                row = {
                    "N": N,
                    "K": K,
                    "seed": seed,
                    **summary
                }
                all_rows.append(row)
                
    final_df = pd.DataFrame(all_rows)
    os.makedirs("results", exist_ok=True)
    final_df.to_csv("results/consensus_k_sweep.csv", index=False)
    
    # Print summary
    print("\nSummary (Viol Rate):")
    for N in N_list:
        for K in K_list:
            sub = final_df[(final_df["N"] == N) & (final_df["K"] == K)]
            print(f"N={N}, K={K}: {sub['budget_viol_rate'].mean():.3f}")

if __name__ == "__main__":
    run_consensus_k_sweep()
