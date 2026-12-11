import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]
_OUT = _ROOT / 'output' / 'revision2'; _OUT.mkdir(parents=True, exist_ok=True); _os.chdir(_OUT)
_sys.path.insert(0, str(_ROOT / 'src'))
import pandas as pd, numpy as np
from scipy.stats import wilcoxon
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
x = pd.read_pickle('r4.pkl')
L = ['GPT', '0.0', '0.15', '0.3', '0.5', '0.75', '1.0', 'rev']
g = x[x.lvl.isin(L)]
t = g.groupby(['method', 'lvl']).f1.mean().unstack()[L]
dat = g[g.method == 'arc'].groupby('lvl').f1_data.mean()[L]
print('== A. data-side controls (mean F1, 885 runs x 3 bases) ==')
A = t.loc[['arc', 'boot_upd', 'boot_only', 'boot_hc', 'boot_pc', 'fixedw_0.8', 'soft']].copy()
A.loc['data'] = dat
print(A.round(3).to_string())

def ds_test(m1, m2, lvl):
    a = g[(g.method == m1) & (g.lvl == lvl)].groupby('dataset').f1.mean()
    b = g[(g.method == m2) & (g.lvl == lvl)].groupby('dataset').f1.mean()
    d = (a - b).dropna()
    p = wilcoxon(d).pvalue if (d != 0).any() else 1.0
    return d.mean(), int((d > 0).sum()), len(d), p
print('\n== A2. ARC minus control, dataset level (20 graphs), Wilcoxon ==')
for m2 in ['boot_upd', 'boot_only', 'fixedw_0.8', 'soft']:
    for lvl in L:
        mu, w, n, p = ds_test('arc', m2, lvl)
        print(f'arc-{m2:10s} {lvl:5s} diff={mu:+.3f} wins={w}/{n} p={p:.3g}')
print('\n== B. one-at-a-time hyperparameters ==')
hp = ['arc'] + sorted([m for m in t.index if m.startswith('hp_')])
B = t.loc[hp].copy()
B['worst_vs_bootupd'] = (B[L] - t.loc['boot_upd', L]).min(axis=1)
B['mean_over_lvls'] = B[L].mean(axis=1)
print(B.round(3).to_string())
print('\n== C. alternative error mechanisms ==')
mech = x[x.lvl.str.startswith('mech_')]
C = mech.groupby(['lvl', 'method']).f1.mean().unstack()
C['data'] = mech[mech.method == 'arc'].groupby('lvl').f1_data.mean()
C['order_acc'] = mech[mech.method == 'arc'].groupby('lvl').order_acc.mean()
print(C[['order_acc', 'arc', 'fixedw_0.8', 'soft', 'conflict_c0.55', 'boot_only', 'data']].round(3).to_string())
for lvl in sorted(mech.lvl.unique()):
    for m2 in ['fixedw_0.8', 'boot_only', 'soft']:
        a = mech[(mech.method == 'arc') & (mech.lvl == lvl)].groupby('dataset').f1.mean()
        b = mech[(mech.method == m2) & (mech.lvl == lvl)].groupby('dataset').f1.mean()
        d = (a - b).dropna(); p = wilcoxon(d).pvalue if (d != 0).any() else 1.0
        print(f'{lvl:18s} arc-{m2:10s} diff={d.mean():+.3f} wins={(d>0).sum()}/{len(d)} p={p:.3g}')
print('\n== D. injected shared PC/HC errors ==')
sh = x[x.lvl.isin(['GPT', '1.0', 'rev']) & x.setting.isin(['gpt', 'rho_1.0_r0', 'rho_rev_r0'])]
D = sh.groupby(['setting', 'method']).f1.mean().unstack()
print(D[['arc', 'shared_0.5_arc', 'shared_1_arc', 'boot_only', 'shared_0.5_boot', 'shared_1_boot']].round(3).to_string())
for s in ['arc', 'shared_0.5_arc', 'shared_1_arc']:
    q = sh[sh.method == s]
    print(s, 'rel_pc(est)=%.3f real_pc=%.3f' % (q.rel_pc.mean(), q.real_pc.mean()))
print('\n== E. evidence diagnostic (n_eff_llm < 4) ==')
a = g[g.method == 'arc'].copy()
a['flag'] = a.neff_llm < 4
bu = g[g.method == 'boot_upd'][['dataset', 'n', 'seed', 'base', 'setting', 'f1']].rename(columns={'f1': 'f1_bu'})
a = a.merge(bu, on=['dataset', 'n', 'seed', 'base', 'setting'])
for lvl in L:
    q = a[a.lvl == lvl]
    loss = (q.f1_bu - q.f1).clip(lower=0)
    print(f'{lvl:5s} flagged={q.flag.mean():.2f} loss_share_in_flag={loss[q.flag].sum()/max(loss.sum(),1e-9):.2f} '
          f'unflag: arc={q[~q.flag].f1.mean():.3f} bu={q[~q.flag].f1_bu.mean():.3f} data={q[~q.flag].f1_data.mean():.3f} | '
          f'flag: arc={q[q.flag].f1.mean():.3f} bu={q[q.flag].f1_bu.mean():.3f} data={q[q.flag].f1_data.mean():.3f}')
print('neff_llm by p (GPT):'); print(a[a.lvl == 'GPT'].groupby('p').neff_llm.median().round(2).to_string())
