"""Generate Figure 4: Latency Asymmetry vs Spectral-Efficiency Ratio (kappa).

Reads from results/k_pooled_analysis.csv — event-weighted pooled fractions
over 100 seeds. Produces the figure referenced as Fig. 4 in the paper.
"""
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 10,
})

df = pd.read_csv("results/k_pooled_analysis.csv")

# Drop the duplicate main_experiment row (NaN k_ratio)
df = df.dropna(subset=["k_ratio"]).reset_index(drop=True)

k_vals = df["k_ratio"].values
embb_pct = df["pooled_embb_frac"].values * 100

fig, ax = plt.subplots(figsize=(4.8, 3.4))

ax.plot(k_vals, embb_pct,
        marker='o', color='#e74c3c', linewidth=2.2,
        markersize=8, label=r"eMBB-worse fraction")

# 50% equal-penalty reference line
ax.axhline(50, color='#7f8c8d', linestyle='--', linewidth=1.2, label="Equal penalty (50%)")

# Annotate each data point
for k, y in zip(k_vals, embb_pct):
    ax.annotate(f"{y:.1f}%", xy=(k, y), xytext=(0, 8),
                textcoords="offset points", ha='center', fontsize=9)

ax.set_xlabel(r"Spectral-efficiency ratio $\kappa = k_S / k_{S'}$")
ax.set_ylabel("eMBB-worse events (%)")
ax.set_title(r"Latency Asymmetry vs $\kappa$")
ax.set_xticks(k_vals)
ax.set_xticklabels([f"{k:.2f}" for k in k_vals])
ax.set_ylim(0, 110)
ax.legend(framealpha=0.9)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("figures/k_sweep.png", dpi=300, bbox_inches='tight')
plt.savefig("figures/k_sweep.pdf", bbox_inches='tight')
print("Saved figures/k_sweep.png and figures/k_sweep.pdf")
print(f"kappa values: {list(k_vals)}")
print(f"eMBB-worse %: {[f'{v:.1f}' for v in embb_pct]}")
