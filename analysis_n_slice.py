import pandas as pd
from dataclasses import replace
from config import get_default_config
from experiment import run_experiment
from scipy.stats import spearmanr

def evaluate_config(name, cfg, T=200, n_seeds=100):
    print(f"\n=== Evaluating {name} Configuration ===")
    df = run_experiment(cfg, [("per_agent", 0.8)], n_seeds=n_seeds)
    
    tv = (df["budget_viol_rate"] * T).round().astype(int)
    total_violations_scalar = tv.sum()
    print(f"Total Budget Violations (events): {total_violations_scalar}")
    
    # 1. SCHEMA SANITY CHECK
    # Sum of all penalty_count_* columns must equal budget_violations exactly per row
    penalty_cols = [c for c in df.columns if c.startswith("penalty_count_")]
    row_penalty_sums = df[penalty_cols].sum(axis=1)
    
    discrepancy = (row_penalty_sums - tv).abs().sum()
    if discrepancy == 0:
        print("  [SANITY CHECK PASS] sum(penalty_count_*) == budget_violations for all rows")
    else:
        print(f"  [SANITY CHECK FAIL] Found discrepancy of {discrepancy} events across rows")
    
    if total_violations_scalar == 0:
        print("No violations observed.")
        return
        
    for s in cfg.k.keys():
        col = f"penalty_count_{s}"
        if col in df.columns:
            count = df[col].sum()
            frac = count / total_violations_scalar * 100.0
            print(f"  {s:5s} (k={cfg.k[s]:.1f}): {count:4.0f} events ({frac:.1f}%)")
            
    if "penalty_count_equal" in df.columns:
        eq_count = df["penalty_count_equal"].sum()
        eq_frac = eq_count / total_violations_scalar * 100.0
        print(f"  equal : {eq_count:4.0f} events ({eq_frac:.1f}%)")
        
    return df

def main():
    cfg = get_default_config()
    
    # 3-Slice Config
    cfg_3 = replace(cfg, 
        k={"vr": 1.5, "video": 1.2, "embb": 1.0},
        a_base={"vr": 2.8, "video": 2.2, "embb": 2.0},
        L_max={"vr": 5.0, "video": 10.0, "embb": 20.0},
        b_min={"vr": 0.0, "video": 0.0, "embb": 0.0},
        b_max={"vr": 10.0, "video": 10.0, "embb": 10.0},
    )
    evaluate_config("3-Slice", cfg_3)
    
    # 4-Slice Config
    cfg_4 = replace(cfg,
        k={"vr": 1.5, "video": 1.2, "embb": 1.0, "iot": 0.8},
        a_base={"vr": 2.2, "video": 1.9, "embb": 1.6, "iot": 1.3},
        L_max={"vr": 5.0, "video": 10.0, "embb": 20.0, "iot": 40.0},
        b_min={"vr": 0.0, "video": 0.0, "embb": 0.0, "iot": 0.0},
        b_max={"vr": 10.0, "video": 10.0, "embb": 10.0, "iot": 10.0},
    )
    df_4 = evaluate_config("4-Slice", cfg_4)
    
    print("\n=== Rank Correlation (Spearman) across N=2,3,4 ===")
    # N=2 from prior results
    k_vals = [1.5, 1.0] # VR, eMBB
    shares = [4.3, 88.7]
    
    # N=3
    k_vals.extend([1.5, 1.2, 1.0])
    shares.extend([1.3, 18.5, 78.4])
    
    # N=4
    k_vals.extend([1.5, 1.2, 1.0, 0.8])
    shares.extend([0.1, 1.2, 12.7, 85.8])
    
    corr, p = spearmanr(k_vals, shares)
    print(f"k_values: {k_vals}")
    print(f"shares:   {shares}")
    print(f"Spearman rank correlation: {corr:.3f} (p={p:.4f})")

if __name__ == "__main__":
    main()
