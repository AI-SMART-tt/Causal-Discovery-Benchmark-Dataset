import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = next((p for p in _Path(__file__).resolve().parents if (p / 'src').is_dir()))
_os.chdir(_ROOT)
_sys.path.insert(0, str(_ROOT / 'src'))
for _d in ('tables', 'figures', 'latex', 'tmp'):
    (_ROOT / 'output' / _d).mkdir(parents=True, exist_ok=True)
import pandas as pd, numpy as np
from scipy import stats
rng = np.random.default_rng(5)
M = pd.read_csv(_os.path.join(_os.environ.get('ARC_RESULTS', 'results'), 'results_main.csv'), low_memory=False)
M = M[M.variant == 'main']
C = pd.read_csv(_os.path.join(_os.environ.get('ARC_RESULTS', 'results'), 'results_corruption.csv'), low_memory=False)
C['rho'] = C.rho.astype(str)
S = pd.read_csv('results/extras/softprior.csv')
S = S[S.variant == 'main']
LN = {'pc_cl': 'PC', 'ges_cl': 'GES', 'hc_bic_lite': 'HC-BIC'}
meths = ['data', 'order_on_cpdag', 'mec_consistent', 'hard', 'soft', 'arc']
print(M.method.unique())
t = M[M.method.isin(meths)].groupby(['method', 'base']).f1.mean().unstack()
t['all'] = M[M.method.isin(meths)].groupby('method').f1.mean()
print(t.round(3))
sp = S[S.prior == 'gpt_blind_consensus'].groupby('method').f1.mean()
print(sp.round(3))
for rho in ['0.5', '1.0', 'rev']:
    z = C[C.rho == rho]
    a = z.groupby('method').f1.mean()
    h = z[z.base == 'hc_bic_lite'].groupby('method').f1.mean()
    print(rho, a.round(3).to_dict())
    print('  HC', h.round(3).to_dict())
    s = S[S.prior == f'corrupt_{rho}']
    print('  softprior', round(s.f1.mean(), 3), len(s))
key = ['dataset', 'n', 'seed', 'base', 'rho', 'rep']
dref = C[C.method == 'data'].set_index(key).f1
for rho in ['0.5', '1.0', 'rev']:
    out = {}
    for m in ['order_on_cpdag', 'mec_consistent', 'hard_skeleton', 'arc']:
        x = C[(C.method == m) & (C.rho == rho)].set_index(key).f1
        out[m] = round(float((x < dref.reindex(x.index) - 1e-05).mean()), 3)
    dh = M[(M.method == 'data') & (M.base == 'hc_bic_lite')].set_index(['dataset', 'n', 'seed']).f1
    s = S[S.prior == f'corrupt_{rho}'].set_index(['dataset', 'n', 'seed']).f1
    out['softprior(vs HC data)'] = round(float((s < dh.reindex(s.index) - 1e-05).mean()), 3)
    xa = C[(C.method == 'arc') & (C.rho == rho) & (C.base == 'hc_bic_lite') & (C.rep == 0)].set_index(['dataset', 'n', 'seed']).f1
    out['arc_HC'] = round(float((xa < dh.reindex(xa.index) - 1e-05).mean()), 3)
    print(rho, out)
