"""Calibrate EWMA alpha to find the value that still produces violations."""
import numpy as np
from dataclasses import replace
from config import get_default_config
from experiment import run_single_episode

cfg = get_default_config()

print("EWMA Alpha Calibration (5 seeds, rho=0.8)")
print("=" * 60)

for alpha in [0.05, 0.1, 0.15, 0.2, 0.3, 0.5]:
    viols = []
    lats = []
    for seed in range(5):
        cfg_run = replace(cfg, rho=0.8, ewma_alpha=alpha)
        rng = np.random.default_rng(seed)
        m = run_single_episode(cfg_run, "per_agent_ewma", rng)
        s = m.summary()
        viols.append(s["budget_viol_rate"])
        lats.append(s["mean_latency_embb"])

    avg_viol = sum(viols) / len(viols)
    avg_lat = sum(lats) / len(lats)
    print(f"  alpha={alpha:.2f}: viol_rate={avg_viol:.4f}  lat_embb={avg_lat:.4f}  "
          f"per-seed={[f'{v:.3f}' for v in viols]}")
