import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]
_OUT = _ROOT / 'output' / 'revision2'; _OUT.mkdir(parents=True, exist_ok=True); _os.chdir(_OUT)
_sys.path.insert(0, str(_ROOT / 'src'))
import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'; TXT, TXT2, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': TXT2, 'axes.labelcolor': TXT, 'xtick.color': TXT2, 'ytick.color': TXT2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'lines.linewidth': 2})
r = pd.read_csv('r6.csv'); a = r[r.method == 'arc'].copy(); a['flag'] = a.neff_llm < 4
fig, ax = plt.subplots(1, 4, figsize=(16, 4.1))

bins = [0, 0.1, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0001]
for f, col, lab in [(False, BLUE, 'enough data evidence (n_eff ≥ 4)'), (True, ORANGE, 'little data evidence (n_eff < 4)')]:
    q = a[a.flag == f]; g = q.groupby(pd.cut(q.real_L, bins, include_lowest=True), observed=True).agg(x=('real_L', 'mean'), y=('a_llm', 'mean'))
    ax[0].plot(g.x, g.y, 'o-', color=col, ms=6, label=lab)
ax[0].plot([0, 1], [0, 1], ':', color=TXT2, lw=1); ax[0].axhline(0.8, color=TXT2, lw=0.8, ls='--')
ax[0].text(0.02, 0.82, 'prior a0_L = 0.8', color=TXT2, fontsize=8)
ax[0].set_xlabel('True edge-level accuracy of the order'); ax[0].set_ylabel('Estimated order reliability a_L')
ax[0].set_title('(a) Order reliability: estimate vs truth', color=TXT, fontsize=10); ax[0].legend(fontsize=7.5, frameon=False, loc='lower right')

bins = [0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0001]
g = a.groupby(pd.cut(a.real_pc, bins, include_lowest=True), observed=True).agg(x=('real_pc', 'mean'), y=('a_pc', 'mean'), n=('a_pc', 'size'))
ax[1].plot(g.x, g.y, 'o-', color=BLUE, ms=6, label='estimated a_PC (ARC)')
ax[1].plot([0, 1], [0, 1], ':', color=TXT2, lw=1); ax[1].axhline(0.5, color=TXT2, lw=0.8, ls='--')
ax[1].text(0.02, 0.52, 'lower bound a_PC ≥ 0.5', color=TXT2, fontsize=8)
for x_, y_, n_ in zip(g.x, g.y, g.n): ax[1].annotate(f'{n_/len(a):.0%}', (x_, y_), textcoords='offset points', xytext=(0, 7), ha='center', fontsize=7, color=TXT2)
ax[1].set_xlabel('True orientation accuracy of PC bootstrap votes'); ax[1].set_ylabel('Estimated PC reliability a_PC')
ax[1].set_title('(b) PC reliability (labels: share of runs)', color=TXT, fontsize=10); ax[1].legend(fontsize=7.5, frameon=False, loc='lower right')
for k in (0, 1): ax[k].set_xlim(-0.02, 1.02); ax[k].set_ylim(0, 1.02); ax[k].grid(color=GRID, lw=0.6)

s = pd.read_csv('r5.csv'); s['lvl'] = s.lvl.astype(str)
for k, (sub, title) in enumerate([(s, '(c) All 20 graphs'), (s[s.p <= 10], '(d) Graphs with ≤ 10 nodes')]):
    t = sub[sub.lvl.isin(['GPT', 'rev'])].groupby(['method', 'lvl']).f1.mean().unstack()
    fx = t.loc[[m for m in t.index if m.startswith('fixedL')]]; fx['w'] = [float(m.split('_')[1]) for m in fx.index]; fx = fx.sort_values('w')
    oth = t.loc[[m for m in t.index if m.startswith('arc_') and m != 'arc_a0.8_k4']]
    ax[k + 2].plot(fx.rev, fx.GPT, 'o-', color=BLUE, ms=5, label='fixed order weight a_L (same data channel)')
    ax[k + 2].plot(oth.rev, oth.GPT, 'o', color=AQUA, ms=5, alpha=0.9, label='ARC, other 27 settings of a0_L and k')
    d = t.loc['arc_a0.8_k4']; ax[k + 2].plot(d.rev, d.GPT, 'D', color=ORANGE, ms=9, mec='white', mew=1.5, label='ARC, default (a0_L = 0.8, k = 4)')
    for w in (0.5, 0.6, 0.7, 0.8, 0.95):
        row = fx[np.isclose(fx.w, w)].iloc[0]; ax[k + 2].annotate(f'a_L={w:g}', (row.rev, row.GPT), textcoords='offset points', xytext=((-44, 2) if w == 0.5 else (6, -10)), fontsize=7, color=TXT2)
    ax[k + 2].set_xlabel('Directed F1, reversed order'); ax[k + 2].set_ylabel('Directed F1, GPT order prior')
    ax[k + 2].set_title(title, color=TXT, fontsize=10); ax[k + 2].grid(color=GRID, lw=0.6)
ax[2].legend(fontsize=7.5, frameon=False, loc='lower left')
plt.tight_layout(); plt.savefig('fig_R2_step3_reliability_tradeoff.png', dpi=160)
print('ok')
