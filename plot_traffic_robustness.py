import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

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
    vr_frac = df['vr_worse_events'].sum() / tv * 100.0
    eq_frac = df['equal_events'].sum() / tv * 100.0
    
    return viol_rate, embb_frac, vr_frac, eq_frac

def main():
    os.makedirs('figures', exist_ok=True)
    
    models = ['Bernoulli', 'Pareto', 'MMPP']
    files = ['results/main_experiment.csv', 'results/pareto_trace.csv', 'results/mmpp_trace.csv']
    
    viol_pa = []
    viol_jq = []
    embb_pa = []
    vr_pa = []
    eq_pa = []
    
    for f in files:
        v_pa, e_pa, vr_pa_val, eq_pa_val = get_stats(f, 'per_agent')
        v_jq, _, _, _ = get_stats(f, 'joint_qp')
        
        viol_pa.append(v_pa)
        viol_jq.append(v_jq)
        embb_pa.append(e_pa)
        vr_pa.append(vr_pa_val)
        eq_pa.append(eq_pa_val)
        
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    
    # Left Panel: Budget Violation Rate
    x = np.arange(len(models))
    width = 0.35
    
    ax1.bar(x - width/2, viol_pa, width, label='per_agent', color='#d95f02')
    ax1.bar(x + width/2, viol_jq, width, label='joint_qp', color='#1b9e77')
    ax1.set_ylabel('Budget Violation Rate (%)')
    ax1.set_title('Budget Robustness')
    ax1.set_xticks(x)
    ax1.set_xticklabels(models)
    ax1.legend()
    ax1.grid(axis='y', linestyle='--', alpha=0.7)
    ax1.set_ylim(0, max(viol_pa) * 1.2)
    for i, v in enumerate(viol_pa):
        ax1.text(i - width/2, v + 1, f'{v:.1f}%', ha='center')
    for i, v in enumerate(viol_jq):
        ax1.text(i + width/2, v + 1, f'{v:.1f}%', ha='center')
        
    # Right Panel: Asymmetry Breakdown for per_agent
    ax2.bar(x, embb_pa, label='eMBB Worse', color='#e41a1c')
    ax2.bar(x, vr_pa, bottom=embb_pa, label='VR Worse', color='#377eb8')
    ax2.bar(x, eq_pa, bottom=[i+j for i,j in zip(embb_pa, vr_pa)], label='Equal Penalty', color='#999999')
    
    ax2.set_ylabel('Penalty Distribution (%)')
    ax2.set_title('per_agent Asymmetry Breakdown')
    ax2.set_xticks(x)
    ax2.set_xticklabels(models)
    ax2.legend(loc='lower center')
    ax2.set_ylim(0, 100)
    
    for i in range(len(models)):
        ax2.text(i, embb_pa[i]/2, f'{embb_pa[i]:.1f}%', ha='center', color='white', fontweight='bold')
        if vr_pa[i] > 5:
            ax2.text(i, embb_pa[i] + vr_pa[i]/2, f'{vr_pa[i]:.1f}%', ha='center', color='white', fontweight='bold')
            
    plt.tight_layout()
    plt.savefig('figures/traffic_robustness.png', dpi=300)
    print("Saved figures/traffic_robustness.png")

if __name__ == '__main__':
    main()
