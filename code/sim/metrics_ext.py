"""Extra fairness metrics used by the extended experiments.

The paper metric remains incremental MAC latency at violation windows.
These helpers add tail latency and SLA misses without changing that definition.
"""

from __future__ import annotations

import numpy as np


# Service-motivated caps: VR ~20 ms, eMBB ~50 ms, with Delta = 10 ms.
SLA_STEPS = {"vr": 2.0, "embb": 5.0}


def episode_tail_metrics(latencies: dict[str, list[float]], sla_steps: dict[str, float] | None = None) -> dict:
    sla = sla_steps or SLA_STEPS
    out = {}
    for s, series in latencies.items():
        arr = np.asarray(series, dtype=float)
        out[f"p95_latency_{s}"] = float(np.percentile(arr, 95)) if len(arr) else 0.0
        cap = float(sla.get(s, np.inf))
        out[f"sla_miss_{s}"] = float(np.mean(arr > cap)) if len(arr) else 0.0
    if latencies:
        out["sla_miss_avg"] = float(np.mean([out[f"sla_miss_{s}"] for s in latencies]))
    return out
