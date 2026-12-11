import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = next((p for p in _Path(__file__).resolve().parents if (p / 'src').is_dir()))
_os.chdir(_ROOT)
_sys.path.insert(0, str(_ROOT / 'src'))
for _d in ('tables', 'figures', 'latex', 'tmp'):
    (_ROOT / 'output' / _d).mkdir(parents=True, exist_ok=True)
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
T, O = (sys.argv[1], sys.argv[2])
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10.5, 'axes.labelsize': 11, 'xtick.labelsize': 10, 'ytick.labelsize': 10, 'legend.fontsize': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.8, 'axes.grid': False, 'pdf.fonttype': 42, 'savefig.dpi': 300})
NODES = {'asia': 8, 'cancer': 5, 'earthquake': 5, 'survey': 6, 'sachs': 11, 'child': 20, 'insurance': 27, 'alarm': 37, 'mildew': 35, 'cancer_paper_repo': 5, 'asia_paper_repo': 8, 'child_paper_repo': 20, 'earthquake_paper_repo': 5, 'survey_paper_repo': 6, 'insurance_paper_repo': 27, 'covid_paper_repo': 11, 'alzheimers_paper_repo': 11, 'neuropathic_paper_repo': 24, 'asia_m': 7, 'neuropathic_observable_c6c7': 26}
rng = np.random.default_rng(7)

def block(df):
    g = df.groupby('dataset').f1.agg(['sum', 'count'])
    s, c = (g['sum'].to_numpy(), g['count'].to_numpy())
    idx = rng.integers(0, len(s), (2000, len(s)))
    b = s[idx].sum(1) / c[idx].sum(1)
    return (s.sum() / c.sum(), *np.percentile(b, [2.5, 97.5]))
C = pd.read_csv(_os.path.join(_os.environ.get('ARC_RESULTS', 'results'), 'results_corruption.csv'), low_memory=False)
C['rho'] = C.rho.astype(str)
S = pd.read_csv(f'{T}/T3c_fixed_rules_stated_confidence.csv')
S['rho'] = S.rho.astype(str)
S = S[(S.method == 'conflict') & (S.conf == 0.55)].assign(method='fixed_low')
C = pd.concat([C[C.method.isin(['data', 'hard_skeleton', 'arc', 'order_on_cpdag', 'mec_consistent'])], S], ignore_index=True)
C = C[C.rho != '0.0']
key = ['dataset', 'n', 'seed', 'base', 'rho', 'rep']
dref = C[C.method == 'data'].set_index(key).f1
C['size'] = C.dataset.map(lambda x: 'large' if NODES[x] >= 20 else 'small')
rows = []
for scope, sub in [('all', C), ('large', C[C['size'] == 'large']), ('small', C[C['size'] == 'small'])]:
    for (rho, m), d in sub.groupby(['rho', 'method']):
        acc = sub[(sub.rho == rho) & (sub.method == 'hard_skeleton')].prior_edge_acc.mean()
        mu, lo, hi = block(d)
        x = d.set_index(key).f1
        rows.append(dict(scope=scope, rho=rho, method=m, acc=acc, f1=mu, lo=lo, hi=hi, below=(x < dref.reindex(x.index) - 1e-05).mean()))
R = pd.DataFrame(rows)
R.to_csv(f'{O}/fig_prior_corruption_data.csv', index=False)
COL = {'data': '#7a7a78', 'hard_skeleton': '#eb6834', 'fixed_low': '#eda100', 'arc': '#2a78d6', 'order_on_cpdag': '#1baf7a', 'mec_consistent': '#1baf7a'}
SER = [('hard_skeleton', 'Fixed rules (stated confidence 0.75)', 's', '-'), ('fixed_low', 'Fixed rules (stated confidence 0.55)', 'D', '-'), ('arc', 'ARC', 'o', '-'), ('order_on_cpdag', 'Order on CPDAG', '^', '--'), ('mec_consistent', 'Class-consistent', 'v', ':')]
fig, axes = plt.subplots(2, 2, figsize=(9.6, 7.8))
axes = axes.ravel()

def lab(ax, s):
    ax.text(0.5, -0.25, s, transform=ax.transAxes, ha='center', va='top', fontsize=11.5)
for ax, scope, s in zip(axes[:3], ['all', 'large', 'small'], ['(a) All graphs', '(b) Graphs with at least 20 nodes', '(c) Graphs with fewer than 20 nodes']):
    d = R[R.scope == scope]
    hs = [ax.axhline(d[d.method == 'data'].f1.mean(), color=COL['data'], lw=1.4, ls=(0, (4, 2)), label='Data only')]
    for m, l, mk, ls in SER:
        g = d[d.method == m].sort_values('acc')
        ax.fill_between(g.acc, g.lo, g.hi, color=COL[m], alpha=0.1, lw=0)
        hs.append(ax.plot(g.acc, g.f1, color=COL[m], marker=mk, ms=5.5, lw=1.8, ls=ls, mec='white', mew=0.8, label=l)[0])
    ax.set_xlim(-0.03, 1.0)
    ax.set_ylim(-0.02, 0.95)
    ax.set_xlabel('Edge accuracy of the supplied order')
    ax.set_ylabel('Directed F1')
    lab(ax, s)
ax = axes[3]
d = R[R.scope == 'all']
for m, l, mk, ls in SER:
    g = d[d.method == m].sort_values('acc')
    ax.plot(g.acc, g.below, color=COL[m], marker=mk, ms=5.5, lw=1.8, ls=ls, mec='white', mew=0.8)
ax.set_xlim(-0.03, 1.0)
ax.set_ylim(-0.02, 1.0)
ax.set_xlabel('Edge accuracy of the supplied order')
ax.set_ylabel('Share of runs below data-only F1')
lab(ax, '(d) Negative-transfer rate')
fig.legend(hs, [h.get_label() for h in hs], loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0), columnspacing=1.4, handlelength=2.4)
fig.tight_layout(rect=(0, 0, 1, 0.93), h_pad=3.4, w_pad=2.2)
fig.savefig(f'{O}/fig_prior_corruption.pdf', bbox_inches='tight')
fig.savefig(f'{O}/fig_prior_corruption.png', bbox_inches='tight', dpi=200)
print(R[R.scope == 'all'].pivot(index='rho', columns='method', values='f1').round(3))
