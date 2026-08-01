"""Phase 1 sanity: verify EWMA shield produces fewer but non-zero violations."""
import numpy as np
from dataclasses import replace
from config import get_default_config
from experiment import run_single_episode

cfg = get_default_config()

print("Phase 1 EWMA Sanity Check (3 seeds, rho=0.8)")
print("=" * 60)

for cond in ["per_agent", "per_agent_ewma", "joint_qp"]:
    viols = []
    lats = []
    for seed in range(3):
        cfg_run = replace(cfg, rho=0.8)
        rng = np.random.default_rng(seed)
        m = run_single_episode(cfg_run, cond, rng)
        s = m.summary()
        viols.append(s["budget_viol_rate"])
        lats.append(s["mean_latency_embb"])
    
    avg_viol = sum(viols) / len(viols)
    avg_lat = sum(lats) / len(lats)
    print(f"  {cond:18s}: viol_rate={avg_viol:.4f}  lat_embb={avg_lat:.4f}")
    print(f"    per-seed viols: {[f'{v:.3f}' for v in viols]}")

print()
print("Expected: per_agent > per_agent_ewma > joint_qp (= 0)")
