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
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from pathlib import Path
for f in ['/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf', '/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf']:
    try:
        fm.fontManager.addfont(f)
    except Exception:
        pass
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Liberation Serif', 'DejaVu Serif'], 'mathtext.fontset': 'stix', 'font.size': 11.5, 'axes.labelsize': 12, 'xtick.labelsize': 10.5, 'ytick.labelsize': 10.5, 'legend.fontsize': 10.5, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': False, 'axes.linewidth': 0.7})
S = pd.read_csv(sys.argv[1])
G = pd.read_csv(sys.argv[2])
O = Path(sys.argv[3])
O.mkdir(parents=True, exist_ok=True)
NAME = {'golem_castle': 'golem-castle', 'golem_linear_lite': 'golem-linear-lite', 'ica_lingam': 'ica-lingam', 'dagma_linear': 'dagma-linear', 'notears_linear_lite': 'notears-linear-lite', 'notears_castle': 'notears-castle', 'fci_cl': 'fci-cl', 'dag_gnn_castle': 'dag-gnn-castle', 'resit_lingam': 'resit-lingam', 'gran_dag_castle': 'gran-dag-castle', 'direct_lingam': 'direct-lingam', 'cam_uv_lingam': 'cam-uv-lingam'}
FAMILY = {'fci_cl': 'Constraint', 'golem_castle': 'Continuous opt.', 'golem_linear_lite': 'Continuous opt.', 'notears_castle': 'Continuous opt.', 'notears_linear_lite': 'Continuous opt.', 'dagma_linear': 'Continuous opt.', 'ica_lingam': 'Functional/nonparam.', 'direct_lingam': 'Functional/nonparam.', 'resit_lingam': 'Functional/nonparam.', 'cam_uv_lingam': 'Functional/nonparam.', 'dag_gnn_castle': 'Neural', 'gran_dag_castle': 'Neural'}
FC = {'Constraint': '#F28E2B', 'Continuous opt.': '#4C78A8', 'Functional/nonparam.': '#54A24B', 'Neural': '#8C8C8C'}
OURS = {'data': 'Data only', 'arc': 'ARC', 'oracle': 'OracleOrder'}
VAR = [('main', 'tanh, Gaussian noise', '#4C78A8'), ('tanh_laplace', 'tanh, Laplace noise', '#F28E2B'), ('lin_laplace', 'Linear, Laplace noise', '#54A24B')]
fig = plt.figure(figsize=(8.8, 5.2))
gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.05], wspace=0.42)
a = fig.add_subplot(gs[0, 0])
b = fig.add_subplot(gs[0, 1])
m = S[S.variant == 'main']
for _, r in m.iterrows():
    a.scatter(r.shd, r.f1, s=18 + 9 * np.sqrt(r.runtime), color=FC[FAMILY[r.method]], alpha=0.85, edgecolor='white', linewidth=0.6, zorder=3)
g = G[G.variant == 'main'].set_index('method')
for k, mk in [('data', 'D'), ('arc', '*')]:
    a.scatter(g.loc[k, 'shd'], g.loc[k, 'f1'], s=120 if k == 'arc' else 45, marker=mk, color='black' if k == 'arc' else '#5A5A5A', zorder=4)
pos = {'golem_castle': (14.5, 0.625), 'golem_linear_lite': (0.6, 0.7), 'ica_lingam': (16.0, 0.545), 'dagma_linear': (0.6, 0.47), 'notears_linear_lite': (15.0, 0.475), 'notears_castle': (15.0, 0.425), 'fci_cl': (0.6, 0.34), 'dag_gnn_castle': (14.5, 0.3), 'resit_lingam': (26.0, 0.37), 'gran_dag_castle': (19.0, 0.215), 'direct_lingam': (30.5, 0.24), 'cam_uv_lingam': (19.0, 0.06)}
for _, r in m.iterrows():
    tx, ty = pos[r.method]
    a.annotate(NAME[r.method], xy=(r.shd, r.f1), xytext=(tx, ty), fontsize=9.3, va='center', arrowprops=dict(arrowstyle='-', color='#9A9A9A', lw=0.5, shrinkA=0, shrinkB=3))
a.text(g.loc['arc', 'shd'] + 0.9, g.loc['arc', 'f1'], 'ARC', fontsize=10, va='center', fontweight='bold')
a.annotate('Data only', xy=(g.loc['data', 'shd'], g.loc['data', 'f1']), xytext=(14.5, 0.69), fontsize=9.5, va='center', fontweight='bold', arrowprops=dict(arrowstyle='-', color='#9A9A9A', lw=0.5, shrinkA=0, shrinkB=4))
a.set_xlabel('SHD (lower is better)')
a.set_ylabel('Directed F1 (higher is better)')
a.set_xlim(0, 40)
a.set_ylim(-0.02, 1.0)
a.legend(handles=[Line2D([], [], marker='o', ls='', color=c, label=f) for f, c in FC.items()], frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=9.6, handletextpad=0.3, columnspacing=0.8)
a.text(0.5, -0.17, '(a)', transform=a.transAxes, fontsize=12, fontweight='bold', ha='center', va='top')
order = list(m.sort_values('f1').method)
rows = [('oracle', True), ('arc', True), ('data', True)] + [(k, False) for k in reversed(order)]
y = np.arange(len(rows))[::-1]
for yi, (k, ours) in zip(y, rows):
    for j, (v, _, c) in enumerate(VAR):
        src = G if ours else S
        r = src[(src.variant == v) & (src.method == k)].iloc[0]
        yy = yi + (1 - j) * 0.24
        b.plot([r.ci_lo, r.ci_hi], [yy, yy], color=c, lw=1.2, alpha=0.9)
        b.scatter(r.f1, yy, s=16, color=c, zorder=3)
b.axhline(y[2] - 0.5, color='#2F2F2F', lw=0.6, ls=':')
b.set_yticks(y)
b.set_yticklabels([OURS[k] if ours else NAME[k] for k, ours in rows])
for t, (k, ours) in zip(b.get_yticklabels(), rows):
    if ours:
        t.set_fontweight('bold')
b.set_xlim(0, 1.0)
b.set_ylim(-0.6, len(rows) - 0.4)
b.set_xlabel('Directed F1 with 95% bootstrap CI')
b.legend(handles=[Line2D([], [], marker='o', color=c, label=l, lw=1.2) for _, l, c in VAR], frameon=False, loc='lower center', bbox_to_anchor=(0.45, 1.0), ncol=2, fontsize=9.6, handlelength=1.4, columnspacing=0.8)
b.text(0.5, -0.17, '(b)', transform=b.transAxes, fontsize=12, fontweight='bold', ha='center', va='top')
fig.subplots_adjust(left=0.08, right=0.985, top=0.86, bottom=0.14)
fig.savefig(O / 'figure_strong_baselines_panel.pdf', bbox_inches='tight')
fig.savefig(O / 'figure_strong_baselines_panel.png', dpi=200, bbox_inches='tight')
