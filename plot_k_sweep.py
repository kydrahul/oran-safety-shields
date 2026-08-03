"""Generate Figure 6: Consensus K-sweep plot for the paper."""
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

df = pd.read_csv("results/consensus_k_sweep.csv")

fig, ax = plt.subplots(figsize=(4.5, 3.2))

markers = {2: 'o', 10: 's', 50: '^'}
colors = {2: '#e74c3c', 10: '#3498db', 50: '#2ecc71'}

for N in [2, 10, 50]:
    sub = df[df["N"] == N].groupby("K")["budget_viol_rate"].mean().reset_index()
    ax.plot(sub["K"], sub["budget_viol_rate"] * 100,
            marker=markers[N], color=colors[N], linewidth=2,
            markersize=7, label=f"$N={N}$")

ax.set_xlabel("Consensus horizon $K$ (Jacobi rounds)", fontsize=10)
ax.set_ylabel("Budget violation rate (%)", fontsize=10)
ax.set_xticks([0, 1, 2, 3])
ax.legend(fontsize=9, framealpha=0.9)
ax.grid(True, alpha=0.3)
ax.set_ylim(-2, 105)

plt.tight_layout()
plt.savefig("figures/k_sweep.png", dpi=300, bbox_inches='tight')
plt.savefig("figures/k_sweep.pdf", bbox_inches='tight')
print("Saved figures/k_sweep.png and figures/k_sweep.pdf")
