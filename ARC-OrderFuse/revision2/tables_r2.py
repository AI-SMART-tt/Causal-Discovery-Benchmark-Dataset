import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]
_OUT = _ROOT / 'output' / 'revision2'; _OUT.mkdir(parents=True, exist_ok=True); _os.chdir(_OUT)
import pandas as pd
RES = _Path(_os.environ.get('ARC_RESULTS', str(_ROOT / 'results')))
if not RES.is_absolute(): RES = _ROOT / RES
ORDER = ['0.0', '0.15', '0.3', '0.5', '0.75', '1.0', 'rev']
d = pd.read_csv('main.csv', low_memory=False); d['rho'] = d['rho'].astype(str)
c = d[d.prior == 'corrupt']
c.groupby(['method', 'rho']).f1.mean().unstack()[ORDER].round(4).to_csv('S1_corruption_f1_by_method.csv')
g = d[d.prior.isin(['gpt', 'gpt_rankonly'])]
g.groupby(['method', 'prior']).f1.mean().unstack()[['gpt', 'gpt_rankonly']].round(4).to_csv('S2_gpt_prior_f1.csv')
R = pd.read_csv(RES / 'results_priors.csv', low_memory=False); R = R[R.variant == 'main']
M = pd.read_csv(RES / 'results_main.csv', low_memory=False); M = M[(M.variant == 'main') & (M.method == 'data')]
s3 = R.groupby(['prior', 'dataset', 'method']).f1.mean().unstack().reset_index()
s3['acc'] = R.groupby(['prior', 'dataset']).prior_edge_acc.mean().values
s3['best_fixed'] = s3[['hard_skeleton', 'soft']].max(axis=1)
s3 = s3.merge(M.groupby('dataset').f1.mean().rename('data'), on='dataset')
s3 = s3.merge(d[(d.method == 'boot_only') & (d.prior == 'gpt')].groupby('dataset').f1.mean().rename('boot'), on='dataset')
s3['bin'] = pd.cut(s3.acc, [0, 0.8, 0.9, 0.95, 1.0001], labels=['<0.80', '0.80-0.90', '0.90-0.95', '>=0.95'], include_lowest=True)
s3.to_csv('S3_real_priors_dataset_level.csv', index=False)
r = pd.read_csv('r5.csv'); r['lvl'] = r.lvl.astype(str)
L = ['GPT'] + ORDER
s4 = r.groupby(['method', 'lvl']).f1.mean().unstack()[L]
s4.to_csv('S4_fixedL_vs_arc_grid.csv')
fx = s4.loc[[m for m in s4.index if m.startswith('fixedL')]]
reg = fx.max() - s4
out = pd.DataFrame({'max_regret': reg.max(axis=1), 'mean_regret': reg.mean(axis=1), 'worst_level': reg.idxmax(axis=1)})
out.round(4).to_csv('S4b_regret.csv')
print(out.round(3).sort_values('max_regret').to_string())
