import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
})

def get_stats(df_path, cond, rho=0.8, T=200):
    df = pd.read_csv(df_path)
    df = df[(df['condition'] == cond) & (df['rho'] == rho)].copy()
    if len(df) == 0:
        return 0.0, 0.0, 0.0, 0.0

    viol_rate = df['budget_viol_rate'].mean() * 100.0

    df['budget_violations'] = (df['budget_viol_rate'] * T).round().astype(int)
    df['embb_worse_events'] = (df['embb_penalty_fraction'] * df['budget_violations']).round().astype(int)
    df['vr_worse_events'] = (df['vr_penalty_fraction'] * df['budget_violations']).round().astype(int)
    df['equal_events'] = df['budget_violations'] - df['embb_worse_events'] - df['vr_worse_events']

    tv = df['budget_violations'].sum()
    if tv == 0:
        return viol_rate, 0.0, 0.0, 0.0

    embb_frac = df['embb_worse_events'].sum() / tv * 100.0
    vr_frac   = df['vr_worse_events'].sum()  / tv * 100.0
    eq_frac   = df['equal_events'].sum()      / tv * 100.0

    return viol_rate, embb_frac, vr_frac, eq_frac


def annotate_bar_segment(ax, x, y_bottom, height, label,
                          bar_w=0.55, min_inside=12.0,
                          seg_color='#333333'):
    """Label a stacked-bar segment.
    - Large segments (>= min_inside): white bold label centred inside.
    - Thin segments: horizontal leader from the RIGHT edge of the bar
      pointing to the vertical midpoint of the segment, label in seg_color.
    """
    if height < 0.5:
        return
    mid = y_bottom + height / 2
    if height >= min_inside:
        ax.text(x, mid, label, ha='center', va='center',
                color='white', fontweight='bold', fontsize=8)
    else:
        # Right-side horizontal leader: arrow tip at right edge of bar,
        # text offset 10 pt to the right.
        x_tip = x + bar_w / 2
        ax.annotate(
            label,
            xy=(x_tip, mid),
            xytext=(10, 0),
            textcoords='offset points',
            ha='left', va='center',
            fontsize=7.5, color=seg_color,
            arrowprops=dict(
                arrowstyle='-',
                color=seg_color,
                lw=1.0,
                shrinkA=0, shrinkB=2,
            )
        )


def main():
    os.makedirs('figures', exist_ok=True)

    models = ['Bernoulli', 'Pareto', 'MMPP']
    files  = [
        'results/main_experiment.csv',
        'results/pareto_trace.csv',
        'results/mmpp_trace.csv',
    ]

    viol_pa, viol_jq = [], []
    embb_pa, vr_pa, eq_pa = [], [], []

    for f in files:
        v_pa, e_pa, vr_val, eq_val = get_stats(f, 'per_agent')
        v_jq, _, _, _              = get_stats(f, 'joint_qp')
        viol_pa.append(v_pa);  viol_jq.append(v_jq)
        embb_pa.append(e_pa);  vr_pa.append(vr_val);  eq_pa.append(eq_val)

    # ------------------------------------------------------------------ layout
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(4.8, 5.0))
    x     = np.arange(len(models))
    width = 0.38

    # ── Top panel: Budget Violation Rate ───────────────────────────────────────
    bars_pa = ax1.bar(x - width/2, viol_pa, width,
                      label='Factored (Per-Agent)', color='#d95f02')
    bars_jq = ax1.bar(x + width/2, viol_jq, width,
                      label='Joint-QP',             color='#1b9e77')

    ax1.set_ylabel('Budget Violation Rate (%)')
    ax1.set_title('Budget Robustness')
    ax1.set_xticks(x)
    ax1.set_xticklabels(models)
    ax1.set_xlim(-0.6, 2.9)   # extra right margin for label space
    ax1.legend(loc='upper center', bbox_to_anchor=(0.5, 1.38),
               ncol=2, frameon=False)
    ax1.grid(axis='y', linestyle='--', alpha=0.5)
    ax1.set_ylim(0, max(viol_pa) * 1.35)

    # Annotate per_agent bars (above bar)
    for i, v in enumerate(viol_pa):
        ax1.text(i - width/2, v + 0.5, f'{v:.1f}%',
                 ha='center', va='bottom', fontsize=8.5)

    # Annotate joint_qp bars — always visible even at 0 height
    for i, v in enumerate(viol_jq):
        y_label = max(v + 0.5, 1.2)          # lift above baseline
        ax1.text(i + width/2, y_label, f'{v:.1f}%',
                 ha='center', va='bottom', fontsize=8.5, color='#1b9e77')

    # ── Bottom panel: Asymmetry Breakdown ─────────────────────────────────────
    bar_w = 0.55
    ax2.bar(x, embb_pa, width=bar_w,
            label='eMBB Worse',    color='#e41a1c')
    ax2.bar(x, vr_pa,   bottom=embb_pa, width=bar_w,
            label='VR Worse',      color='#377eb8')
    ax2.bar(x, eq_pa,   bottom=[a+b for a,b in zip(embb_pa, vr_pa)], width=bar_w,
            label='Equal Penalty', color='#999999')

    ax2.set_ylabel('Penalty Distribution (%)')
    ax2.set_title('Factored Shield — Asymmetry Breakdown')
    ax2.set_xticks(x)
    ax2.set_xticklabels(models)
    ax2.set_xlim(-0.6, 2.9)   # extra right margin for leader-line labels
    ax2.legend(loc='upper center', bbox_to_anchor=(0.5, -0.14),
               ncol=3, frameon=False)
    ax2.set_ylim(0, 107)

    bar_w = 0.55
    for i in range(len(models)):
        # eMBB Worse (red) — always large, label inside white
        annotate_bar_segment(ax2, i, 0, embb_pa[i],
                             f'{embb_pa[i]:.1f}%',
                             bar_w=bar_w, seg_color='#e41a1c')
        # VR Worse (blue) — thin, right-side leader in blue
        annotate_bar_segment(ax2, i, embb_pa[i], vr_pa[i],
                             f'{vr_pa[i]:.1f}%',
                             bar_w=bar_w, seg_color='#377eb8')
        # Equal Penalty (grey) — thin, right-side leader in grey
        bot_eq = embb_pa[i] + vr_pa[i]
        annotate_bar_segment(ax2, i, bot_eq, eq_pa[i],
                             f'{eq_pa[i]:.1f}%',
                             bar_w=bar_w, seg_color='#666666')

    plt.tight_layout()
    plt.savefig('figures/traffic_robustness.png', dpi=300, bbox_inches='tight')
    plt.savefig('figures/traffic_robustness.pdf',           bbox_inches='tight')
    print("Saved figures/traffic_robustness.png and .pdf")
    print(f"viol_pa  : {[f'{v:.1f}' for v in viol_pa]}")
    print(f"viol_jq  : {[f'{v:.1f}' for v in viol_jq]}")
    print(f"embb_pa  : {[f'{v:.1f}' for v in embb_pa]}")
    print(f"vr_pa    : {[f'{v:.1f}' for v in vr_pa]}")
    print(f"eq_pa    : {[f'{v:.1f}' for v in eq_pa]}")


if __name__ == '__main__':
    main()
