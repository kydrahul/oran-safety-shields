import os
import pandas as pd
from dataclasses import replace
from config import get_default_config
from experiment import run_experiment
import numpy as np

def run_alpha_sweep():
    print("=== EWMA Alpha Sweep ===")
    cfg = get_default_config()
    alpha_list = [0.2, 0.3, 0.5, 0.7]
    conditions = [("per_agent_ewma", 0.8)]
    
    all_results = []
    for a in alpha_list:
        print(f"Running alpha = {a}")
        cfg_a = replace(cfg, ewma_alpha=a)
        df = run_experiment(cfg_a, conditions, n_seeds=100)
        df["alpha"] = a
        all_results.append(df)
        
    final_df = pd.concat(all_results, ignore_index=True)
    os.makedirs("results", exist_ok=True)
    final_df.to_csv("results/alpha_sweep.csv", index=False)
    
    print("Summary:")
    for a in alpha_list:
        sub = final_df[final_df["alpha"] == a]
        print(f"Alpha {a}: Viol Rate = {sub['budget_viol_rate'].mean():.3f}")

if __name__ == "__main__":
    run_alpha_sweep()
