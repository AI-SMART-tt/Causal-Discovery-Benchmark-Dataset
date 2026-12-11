import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]
_OUT = _ROOT / 'output' / 'revision2'; _OUT.mkdir(parents=True, exist_ok=True); _os.chdir(_OUT)
import pandas as pd, numpy as np
from scipy.stats import wilcoxon
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
d = pd.read_csv('r7.csv', low_memory=False)
d['lv'] = d.level.astype(str).str.split('|').str[0]
data = d[d.method == 'data'][['variant', 'dataset', 'n', 'seed', 'base', 'f1']].rename(columns={'f1': 'f1_data'})
x = d[d.method != 'data'].merge(data, on=['variant', 'dataset', 'n', 'seed', 'base'])
K = ['arc_k4', 'arc_k2', 'arc_k1']
def dl(sub, m1, m2):
    a = sub[sub.method == m1].groupby('dataset').f1.mean(); b = sub[sub.method == m2].groupby('dataset').f1.mean()
    dd = (a - b).dropna(); p = wilcoxon(dd).pvalue if (dd != 0).any() else 1.0
    return f'{dd.mean():+.3f} ({(dd > 0).sum()}/{len(dd)}, p={p:.2g})'
L = ['gpt_blind_consensus', '0.0', '0.15', '0.3', '0.5', '0.75', '1.0', 'rev']
for var in ['main', 'tanh_laplace', 'lin_laplace']:
    q = x[(x.variant == var) & (x.flip == 0) & x.family.isin(['prior', 'corrupt'])]
    q = q[(q.family == 'corrupt') | (q.level == 'gpt_blind_consensus')]
    t = q.groupby(['method', 'lv']).f1.mean().unstack()[L]
    t.loc['data'] = q[q.method == 'arc_k4'].groupby('lv').f1_data.mean()[L]
    print(f'== {var}: mean F1 =='); print(t.loc[K + ['boot_upd', 'soft', 'data']].round(3).to_string())
    for m in K:
        print(m, 'vs boot_upd:', ' | '.join(f'{l}: {dl(q[q.lv == l], m, "boot_upd")}' for l in ['gpt_blind_consensus', '1.0', 'rev']))
    for m in K:
        print(m, 'vs soft:', ' | '.join(f'{l}: {dl(q[q.lv == l], m, "soft")}' for l in ['gpt_blind_consensus', '0.0', '0.15']))

q = x[(x.variant == 'main') & (x.flip == 0) & ((x.family == 'corrupt') | (x.level == 'gpt_blind_consensus'))].copy()
q['below'] = (q.f1 - q.f1_data) < -0.005
print('== main: share of runs below data-only =='); print(q[q.method.isin(K + ['boot_upd', 'soft'])].groupby(['method', 'lv']).below.mean().unstack()[L].round(3).to_string())
q['pg'] = pd.cut(q.p, [0, 10, 30, 1000], labels=['p<=10', '11-30', '>30'])
print('== main by graph size (GPT / random / reversed) ==')
print(q[q.method.isin(K + ['boot_upd'])].groupby(['pg', 'method'], observed=True).apply(lambda g: pd.Series({l: g[g.lv == l].f1.mean() for l in ['gpt_blind_consensus', '1.0', 'rev']})).round(3).to_string())

pr = x[(x.variant == 'main') & (x.family == 'prior') & (x.flip == 0)]
cell = pr.groupby(['level', 'dataset', 'method']).f1.mean().unstack()
cell['acc'] = pr[pr.method == 'arc_k4'].groupby(['level', 'dataset']).order_acc.mean()
cell['data'] = pr[pr.method == 'arc_k4'].groupby(['level', 'dataset']).f1_data.mean()
cell['best_fixed'] = cell[['hard_skeleton', 'soft']].max(axis=1)
cell['bin'] = pd.cut(cell.acc, [0, 0.9, 1.0001], labels=['acc<0.9', 'acc>=0.9'], include_lowest=True)
print('== real priors: 160 cells ==', len(cell))
for m in K:
    print(m, 'mean F1 %.3f' % cell[m].mean(), '| cells below data-only:', int((cell[m] < cell.data - 1e-9).sum()), '| below boot_upd:', int((cell[m] < cell.boot_upd - 1e-9).sum()))
    for b, g in cell.groupby('bin', observed=True):
        for ref in ['soft', 'hard_skeleton', 'best_fixed']:
            dd = g[m] - g[ref]; p = wilcoxon(dd).pvalue if (dd != 0).any() else 1
            print(f'   {b}: {m}-{ref} {dd.mean():+.3f} ({(dd>0).sum()}/{len(dd)}, p={p:.2g})')

mm = x[(x.family == 'mech')]
print('== mechanisms =='); print(mm.groupby(['level', 'method']).f1.mean().unstack()[K + ['boot_upd']].round(3).to_string())

st = x[(x.variant == 'main') & ((x.level == 'gpt_blind_consensus') | x.level.isin(['1.0|0', 'rev|0']))]
print('== anchor stress (flip share of HC votes) ==')
print(st[st.method.isin(K + ['boot_upd'])].groupby(['lv', 'flip', 'method']).f1.mean().unstack().round(3).to_string())
