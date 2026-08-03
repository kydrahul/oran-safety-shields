import pandas as pd

df_main = pd.read_csv('results/main_experiment.csv')
print('Unique conditions in main_experiment.csv:', df_main['condition'].unique().tolist())

# Exact filter
subset = df_main[(df_main['condition'] == 'per_agent') & (df_main['rho'] == 0.8)]
print(f'\nFiltered row count: {len(subset)}')
unique_cond = subset['condition'].unique().tolist()
print(f'Unique conditions in subset: {unique_cond}')

mean_rate = subset['budget_viol_rate'].mean()
print(f'\nSimple mean of budget_viol_rate: {mean_rate:.4f} ({mean_rate*100:.2f}%)')
print(f'Reconstructed violations: 3674 / 20000 = {3674/20000:.4f} ({3674/20000*100:.2f}%)')
print('Paper quoted rate: 14.0%')

print('\nWait, could the paper have meant the ewma shield? Let us check per_agent_ewma.')
subset_ewma = df_main[(df_main['condition'] == 'per_agent_ewma') & (df_main['rho'] == 0.8)]
if len(subset_ewma) > 0:
    mean_ewma = subset_ewma['budget_viol_rate'].mean()
    print(f'per_agent_ewma mean viol rate: {mean_ewma:.4f} ({mean_ewma*100:.2f}%)')
