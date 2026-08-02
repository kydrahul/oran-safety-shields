import argparse
import os
from dataclasses import replace
import pandas as pd

from config import get_default_config
from experiment import run_experiment
import plot

def main():
    parser = argparse.ArgumentParser(description="Pilot 2D Sweep (MAC x rho)")
    parser.add_argument("--seeds", type=int, default=10, help="Number of random seeds")
    args = parser.parse_args()

    cfg = get_default_config()
    os.makedirs("results", exist_ok=True)
    os.makedirs("figures", exist_ok=True)

    print(f"STARTING PILOT 2D SWEEP ({args.seeds} seeds)")
    
    mac_schedulers = ["proportional", "max_min", "weighted_pf", "priority"]
    rho_values = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    
    conditions = [
        ("per_agent", rho) for rho in rho_values
    ]
    # Add consensus for a few representative points to save time
    for rho in [0.4, 0.6, 0.8]:
        conditions.append(("consensus", rho))

    all_results = []
    
    for mac in mac_schedulers:
        print(f"\nRunning sweep for MAC Scheduler: {mac}")
        # Custom config for this MAC scheduler
        cfg_mac = replace(cfg, mac_scheduler=mac)
        
        # We only care about the per_agent shield's failure mode for this pilot
        df = run_experiment(cfg_mac, conditions, n_seeds=args.seeds)
        df["mac_scheduler"] = mac
        all_results.append(df)
        
    final_df = pd.concat(all_results, ignore_index=True)
    final_df.to_csv("results/pilot_2d_sweep.csv", index=False)
    print("\nSaved: results/pilot_2d_sweep.csv")
    
    # Generate summary for console
    agg = final_df.groupby(["mac_scheduler", "rho"]).agg({
        "budget_viol_rate": "mean",
        "mean_latency_vr": "mean",
        "mean_latency_embb": "mean",
        "embb_penalty_fraction": "mean",
    }).reset_index()
    
    print("\nSummary of 2D Sweep:")
    print(agg.to_string(index=False))

if __name__ == "__main__":
    main()
