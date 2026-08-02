import time
import argparse
import pandas as pd
import numpy as np

from config import SimConfig
from experiment import run_single_episode

def get_config_for_n_slices(N: int) -> SimConfig:
    k = {f"slice_{i}": 1.0 for i in range(N)}
    k["slice_0"] = 1.5  # One prioritized/efficient slice
    L_max = {f"slice_{i}": 20.0 for i in range(N)}
    L_max["slice_0"] = 5.0
    a_base = {f"slice_{i}": 3.0 for i in range(N)}
    a_base["slice_0"] = 4.0
    b_min = {f"slice_{i}": 0.0 for i in range(N)}
    b_max = {f"slice_{i}": 10.0 for i in range(N)}
    priority_order = [f"slice_{i}" for i in range(N)]
    mac_weights = {f"slice_{i}": 1.0 for i in range(N)}
    B = 5.0 * N  # Scale budget with number of slices

    return SimConfig(
        B=B,
        k=k,
        L_max=L_max,
        a_base=a_base,
        b_min=b_min,
        b_max=b_max,
        priority_order=priority_order,
        mac_weights=mac_weights,
        rho=0.8,
        T=200
    )

def main():
    parser = argparse.ArgumentParser(description="N-Slice Scaling Experiment")
    parser.add_argument("--seeds", type=int, default=10, help="Number of random seeds")
    args = parser.parse_args()

    Ns = [2, 3, 5, 10, 50]
    conditions = ["per_agent", "primal_dual", "joint_qp", "consensus"]
    
    results = []

    for N in Ns:
        print(f"\nEvaluating N={N} slices")
        cfg = get_config_for_n_slices(N)
        
        for cond in conditions:
            total_time = 0.0
            total_viol_rate = 0.0
            
            for seed in range(args.seeds):
                rng = np.random.default_rng(seed)
                
                t0 = time.perf_counter()
                metrics = run_single_episode(cfg, cond, rng)
                t1 = time.perf_counter()
                
                total_time += (t1 - t0)
                summary = metrics.summary()
                total_viol_rate += summary["budget_viol_rate"]
                
            avg_time = (total_time / args.seeds) * 1000.0  # ms
            avg_viol = total_viol_rate / args.seeds
            
            results.append({
                "N": N,
                "Condition": cond,
                "Time_ms": avg_time,
                "Viol_Rate": avg_viol
            })
            print(f"  {cond:15s} : {avg_time:.2f} ms/ep, Viol Rate: {avg_viol:.4f}")

    df = pd.DataFrame(results)
    df.to_csv("results/scaling_table.csv", index=False)
    print("\nSaved scaling table to results/scaling_table.csv")

if __name__ == "__main__":
    main()
