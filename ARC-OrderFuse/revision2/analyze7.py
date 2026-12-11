import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]
_OUT = _ROOT / 'output' / 'revision2'; _OUT.mkdir(parents=True, exist_ok=True); _os.chdir(_OUT)
_sys.path.insert(0, str(_ROOT / 'src'))
import pandas as pd, numpy as np
from scipy.stats import wilcoxon, spearmanr
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
x = pd.read_pickle('r4.pkl')
L = ['GPT', '0.0', '0.5', '1.0', 'rev']
g = x[x.lvl.isin(L)].copy()
g['pgrp'] = pd.cut(g.p, [0, 10, 30, 1000], labels=['p<=10', '11-30', '>30'])
M = ['arc', 'boot_upd', 'fixedw_0.8', 'soft']
def tab(by):
    t = g[g.method.isin(M)].groupby([by, 'lvl', 'method']).f1.mean().unstack()[M]
    d = g[g.method == 'arc'].groupby([by, 'lvl']).f1_data.mean()
    t['data'] = d; t['arc-bu'] = t.arc - t.boot_upd
    return t.reindex(L, level=1)
for by in ['base', 'pgrp', 'collection', 'n']:
    print(f'== by {by} =='); print(tab(by).round(3).to_string())
print('\n== graphs per p group ==', g.drop_duplicates('dataset').groupby('pgrp', observed=True).dataset.apply(list).to_dict())

LL = ['GPT', '0.0', '0.15', '0.3', '0.5', '0.75', '1.0', 'rev']
h = x[x.lvl.isin(LL)].copy(); h['d'] = h.f1 - h.f1_data
print('\n== risk: share of runs below data-only (diff < -0.005) ==')
r = h[h.method.isin(['arc', 'boot_upd', 'boot_only', 'fixedw_0.8', 'soft', 'conflict_c0.55'])]
print(r.groupby(['method', 'lvl']).d.apply(lambda s: (s < -0.005).mean()).unstack()[LL].round(3).to_string())
print('\n== 10th percentile of (method - data) ==')
print(r.groupby(['method', 'lvl']).d.quantile(0.10).unstack()[LL].round(3).to_string())
print('\n== mean shortfall below data, E[min(0, method - data)] ==')
print(r.groupby(['method', 'lvl']).d.apply(lambda s: s.clip(upper=0).mean()).unstack()[LL].round(3).to_string())

a = x[(x.method == 'arc') & x.lvl.isin(LL)].copy()
a['flag'] = a.neff_llm < 4
print('\n== estimated a_L vs order accuracy (per run) ==')
for f, q in a.groupby('flag'):
    rho = spearmanr(q.rel_llm, q.order_acc).correlation
    print(f'flag={f}: n={len(q)} spearman={rho:.3f} mean|a_L - acc|={np.abs(q.rel_llm - q.order_acc).mean():.3f}')
print(a.groupby(['lvl', 'flag']).agg(a_L=('rel_llm', 'mean'), acc=('order_acc', 'mean'), neff=('neff_llm', 'median')).unstack().reindex(LL).round(3).to_string())
