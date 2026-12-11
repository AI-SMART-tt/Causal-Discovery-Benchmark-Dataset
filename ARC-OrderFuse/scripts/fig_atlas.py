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
from pathlib import Path
for f in ['/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf', '/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf']:
    fm.fontManager.addfont(f)
D = pd.read_csv(sys.argv[1])
DATA = Path(sys.argv[2])
O = sys.argv[3]
COLORS = {'blue': '#4C78A8', 'cyan': '#72B7B2', 'orange': '#F58518', 'green': '#54A24B', 'red': '#E45756', 'purple': '#B279A2', 'gray': '#8C8C8C', 'dark': '#2F2F2F', 'positive': '#3B8EA5', 'negative': '#D95F02'}
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Liberation Serif', 'DejaVu Serif'], 'mathtext.fontset': 'stix', 'font.size': 12, 'axes.labelsize': 12.5, 'xtick.labelsize': 10.5, 'ytick.labelsize': 10.5, 'legend.fontsize': 10.5, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': False, 'axes.linewidth': 0.7})

def panel(ax, s):
    ax.text(0.5, -0.2, f'({s})', transform=ax.transAxes, fontsize=12, fontweight='bold', va='top', ha='center', clip_on=False)
coll = {'BNLearn': 'bnlearn', 'LLM-Graphs': 'llm_causal_order_graphs'}
D['edges'] = [len(pd.read_csv(DATA / coll[f] / d / 'edges.csv')) for f, d in zip(D.family, D.dataset)]
D['lab'] = np.where(D.family == 'BNLearn', 'BN:', 'LG:') + D.name.str.replace('--', '–')
D['fam'] = np.where(D.family == 'BNLearn', 'BN', 'LG')
M = D.sort_values('d_arc').reset_index(drop=True)
fam_c = {'BN': COLORS['blue'], 'LG': COLORS['green']}
fig = plt.figure(figsize=(8.8, 8.8))
gs = fig.add_gridspec(2, 2, width_ratios=[1.08, 1.0], hspace=0.36, wspace=0.4)
a, b, c, d = (fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2))
y = np.arange(len(M))
a.axvline(0, color=COLORS['dark'], lw=0.8)
for yi, (_, r) in zip(y, M.iterrows()):
    col = fam_c[r.fam]
    a.plot([0, r.d_arc], [yi, yi], color=col, alpha=0.75, lw=1.2)
    a.scatter(r.d_arc, yi, s=18 + r.edges * 0.8, color=col, edgecolor='white', linewidth=0.4, zorder=3)
a.set_yticks(y)
a.set_yticklabels(M.lab, fontsize=9.2)
a.set_xlabel('Directed-F1 gain of ARC over best data-only learner')
a.set_ylabel('Dataset')
a.set_xlim(-0.02, 0.48)
panel(a, 'a')
pm = [('arc_f1', 'F1', COLORS['blue']), ('arc_precision', 'Precision', COLORS['cyan']), ('arc_recall', 'Recall', COLORS['orange']), ('arc_orient_f1', 'Orient-F1', COLORS['green']), ('arc_skeleton_f1', 'Skeleton-F1', COLORS['purple'])]
P = M.sort_values('d_arc', ascending=False).head(12).iloc[::-1]
yy = np.arange(len(P))
for yi, (_, r) in zip(yy, P.iterrows()):
    vals = [r[k] for k, _, _ in pm]
    b.plot(vals, [yi] * len(vals), color='#CFCFCF', lw=0.6, zorder=1)
for k, l, col in pm:
    b.scatter(P[k], yy, s=22, color=col, zorder=2, label=l)
b.set_yticks(yy)
b.set_yticklabels(P.lab, fontsize=9.2)
b.set_xlim(-0.04, 1.04)
b.set_xlabel('Metric value of ARC')
b.set_ylabel('Dataset')
b.legend(frameon=False, loc='lower left', bbox_to_anchor=(0.0, 0.0), handletextpad=0.25, fontsize=9.5)
panel(b, 'b')
R = M.sort_values('recovery').reset_index(drop=True)
yy = np.arange(len(R))
c.axvline(0, color=COLORS['gray'], lw=0.7)
c.axvline(1, color=COLORS['dark'], lw=0.8, ls='--')
for yi, (_, r) in zip(yy, R.iterrows()):
    col = COLORS['positive'] if r.recovery >= 0 else COLORS['negative']
    c.plot([0, r.recovery], [yi, yi], color=col, alpha=0.75, lw=1.1)
    c.scatter(r.recovery, yi, s=24, color=col, edgecolor='white', linewidth=0.4, zorder=3)
c.set_yticks(yy)
c.set_yticklabels(R.lab, fontsize=9.2)
c.set_xlim(-0.05, 1.08)
c.set_xlabel('OracleOrder headroom recovered by ARC')
c.set_ylabel('Dataset')
panel(c, 'c')
for fam, mk in [('BN', 'o'), ('LG', 's')]:
    s = M[M.fam == fam]
    d.scatter(s.acc, s.d_arc, s=18 + s.edges * 0.8, color=fam_c[fam], marker=mk, alpha=0.82, edgecolor='white', linewidth=0.5, label='BNLearn' if fam == 'BN' else 'LLM-Graphs')
cf = np.polyfit(M.acc, M.d_arc, 1)
g = np.linspace(M.acc.min() - 0.02, 1.0, 50)
d.plot(g, cf[0] * g + cf[1], color=COLORS['dark'], lw=1.0)
for lab, dx, dy in [('BN:Alarm', 0.006, -0.004), ('BN:Mildew', 0.006, 0.004), ('BN:Sachs', 0.006, 0.004), ('LG:Neuropathic', -0.078, 0.004), ('LG:Child', 0.006, -0.012), ('BN:Earthquake', -0.075, -0.004)]:
    r = M[M.lab == lab].iloc[0]
    d.text(r.acc + dx, r.d_arc + dy, lab.split(':')[1], fontsize=10)
d.axhline(0, color=COLORS['gray'], lw=0.7)
d.set_xlim(0.74, 1.02)
d.set_ylim(-0.02, 0.48)
d.set_xlabel('Edge accuracy of the LLM order prior')
d.set_ylabel('Directed-F1 gain of ARC')
d.legend(frameon=False, loc='upper left')
panel(d, 'd')
fig.subplots_adjust(left=0.17, right=0.985, top=0.985, bottom=0.075)
fig.savefig(f'{O}/fig_dataset_atlas.pdf', bbox_inches='tight')
fig.savefig(f'{O}/fig_dataset_atlas.png', dpi=200, bbox_inches='tight')
print(np.corrcoef(M.acc, M.d_arc)[0, 1])
