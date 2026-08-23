"""Benchmark QP solver runtime: mean +/- std over 1000 calls.

Usage: python paper/benchmark_qp_runtime.py
Outputs: mean_ms, std_ms, p99_ms, CPU string
"""
import time
import platform
import numpy as np

try:
    import cvxpy as cp
    SOLVER = "cvxpy"
except ImportError:
    cp = None

try:
    from scipy.optimize import minimize
    SCIPY = True
except ImportError:
    SCIPY = False

def make_qp_problem(n_slices=2, B=10.0, b_min=0.5, b_max=8.0):
    """Return a representative QP input matching the paper's setup."""
    # Greedy proposals slightly above budget (to force projection)
    proposals = np.array([6.2, 5.8])[:n_slices]
    return proposals, B, b_min, b_max

def solve_qp_cvxpy(proposals, B, b_min, b_max):
    b = cp.Variable(len(proposals))
    prob = cp.Problem(
        cp.Minimize(cp.sum_squares(b - proposals)),
        [cp.sum(b) <= B, b >= b_min, b <= b_max]
    )
    prob.solve(solver=cp.OSQP, warm_starting=True, verbose=False)
    return b.value

def solve_qp_scipy(proposals, B, b_min, b_max):
    n = len(proposals)
    from scipy.optimize import LinearConstraint, Bounds
    res = minimize(
        lambda b: np.sum((b - proposals)**2),
        proposals,
        method='SLSQP',
        bounds=Bounds(b_min, b_max),
        constraints={'type': 'ineq', 'fun': lambda b: B - np.sum(b)}
    )
    return res.x

# ── Select solver ──────────────────────────────────────────────────────────
proposals, B, b_min, b_max = make_qp_problem()

if cp is not None:
    solver_fn = lambda: solve_qp_cvxpy(proposals, B, b_min, b_max)
    solver_name = "CVXPY/OSQP"
elif SCIPY:
    solver_fn = lambda: solve_qp_scipy(proposals, B, b_min, b_max)
    solver_name = "SciPy/SLSQP"
else:
    raise RuntimeError("Install cvxpy or scipy to run this benchmark.")

# ── Warm-up ────────────────────────────────────────────────────────────────
print(f"Solver: {solver_name}")
print("Warming up (10 calls)...")
for _ in range(10):
    solver_fn()

# ── Timed runs ─────────────────────────────────────────────────────────────
N_RUNS = 1000
print(f"Timing {N_RUNS} calls...")
times_ms = []
for _ in range(N_RUNS):
    t0 = time.perf_counter()
    solver_fn()
    times_ms.append((time.perf_counter() - t0) * 1000)

times_ms = np.array(times_ms)

# ── Results ────────────────────────────────────────────────────────────────
mean_ms = times_ms.mean()
std_ms  = times_ms.std()
p99_ms  = np.percentile(times_ms, 99)
cpu     = platform.processor() or platform.machine()

print()
print("=" * 50)
print(f"QP Solver Runtime ({solver_name}, N=2 slices)")
print(f"  Mean : {mean_ms:.3f} ms")
print(f"  Std  : {std_ms:.3f} ms")
print(f"  p99  : {p99_ms:.3f} ms")
print(f"  CPU  : {cpu}")
print("=" * 50)
print()
print("Use in paper Table I:")
print(f"  Solver Runtime  |  {mean_ms:.2f} ± {std_ms:.2f} ms  (p99={p99_ms:.2f} ms)")
print(f"  Hardware: {cpu}")
