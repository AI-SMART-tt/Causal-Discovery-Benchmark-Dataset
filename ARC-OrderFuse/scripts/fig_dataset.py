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
from matplotlib.colors import TwoSlopeNorm
D = pd.read_csv(sys.argv[1])
O = sys.argv[2]
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10.5, 'axes.labelsize': 11.5, 'xtick.labelsize': 10.5, 'ytick.labelsize': 10.5, 'legend.fontsize': 10.5, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.8, 'axes.grid': False, 'pdf.fonttype': 42})
D['label'] = np.where(D.family == 'BNLearn', 'BN: ', 'LG: ') + D.name.str.replace('--', '–')
H = D.assign(Hard=D.hard - D.data, Soft=D.soft - D.data, Conflict=D.conflict - D.data, ARC=D.arc - D.data).sort_values('ARC', ascending=False)
M = H[['Hard', 'Soft', 'Conflict', 'ARC']].to_numpy()
fig, ax = plt.subplots(figsize=(6.6, 7.6))
norm = TwoSlopeNorm(vmin=-0.1, vcenter=0.0, vmax=0.45)
im = ax.imshow(M, cmap='PiYG', norm=norm, aspect='auto')
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        v = M[i, j]
        ax.text(j, i, f'{v:+.2f}', ha='center', va='center', fontsize=9.5, color='white' if v > 0.28 else 'black')
ax.set_xticks(range(4))
ax.set_xticklabels(['Hard', 'Soft', 'Conflict-aware', 'ARC'])
ax.set_yticks(range(len(H)))
ax.set_yticklabels(H.label)
ax.set_xlabel('Fusion rule')
ax.set_ylabel('Dataset')
for s in ax.spines.values():
    s.set_visible(False)
ax.tick_params(length=0)
cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
cb.set_label('Directed-F1 change vs. best data-only learner')
cb.outline.set_linewidth(0.6)
fig.tight_layout()
fig.savefig(f'{O}/fig_method_delta_heatmap.pdf', bbox_inches='tight')
fig.savefig(f'{O}/fig_method_delta_heatmap.png', dpi=200, bbox_inches='tight')
plt.close(fig)
sel = ['alarm', 'neuropathic_paper_repo', 'mildew', 'earthquake', 'neuropathic_observable_c6c7']
F = D.set_index('dataset').loc[sel].reset_index()
for pre in ['data_', 'arc_']:
    F[pre + 'undir'] = (F[pre + 'shd'] - F[pre + 'missing_adj'] - F[pre + 'extra_adj'] - F[pre + 'reversed']).clip(lower=0)
F['tick'] = F.label.str.replace(': ', ':\n').str.replace('Neuropathic C6–C7', 'Neuropathic\nC6–C7')
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.6, 5.0), gridspec_kw={'width_ratios': [1.15, 1]})
x = np.arange(len(F))
w = 0.36
cols = {'missing_adj': '#5b7fa6', 'extra_adj': '#eda100', 'reversed': '#d9534f', 'undir': '#9b8ac4'}
names = {'missing_adj': 'Missing', 'extra_adj': 'Extra', 'reversed': 'Reversed', 'undir': 'Undirected (×0.5)'}
for k, (pre, off, alpha) in enumerate([('data_', -w / 2 - 0.02, 0.45), ('arc_', w / 2 + 0.02, 1.0)]):
    bottom = np.zeros(len(F))
    for c in ['missing_adj', 'extra_adj', 'reversed', 'undir']:
        v = F[pre + c].to_numpy()
        a1.bar(x + off, v, w, bottom=bottom, color=cols[c], alpha=alpha, edgecolor='white', linewidth=0.8, label=names[c] if k == 1 else None)
        bottom += v
    for xi, b in zip(x + off, bottom):
        a1.text(xi, b + 0.4, 'D' if pre == 'data_' else 'A', ha='center', va='bottom', fontsize=9, color='#444')
a1.set_xticks(x)
a1.set_xticklabels(F.tick, fontsize=10)
a1.set_xlabel('Dataset')
a1.set_ylabel('Mean SHD component per run')
a1.text(0.5, -0.32, '(a)', transform=a1.transAxes, ha='center', va='top', fontsize=12)
mk = [('data', 'Data only', 'D', '#7a7a78'), ('hard', 'Hard', 'v', '#e87ba4'), ('soft', 'Soft', 's', '#eb6834'), ('arc', 'ARC', 'o', '#2a78d6'), ('oracle', 'OracleOrder', '|', '#222222')]
offs = np.linspace(-0.24, 0.24, len(mk))
for (m, l, s, c), o in zip(mk, offs):
    kw = dict(edgecolor='white', linewidth=0.8) if s != '|' else dict(linewidth=2)
    a2.scatter(x + o, F[m], marker=s, s=46 if s != '|' else 120, color=c, label=l, zorder=3, **kw)
for xi in x:
    a2.vlines(xi + offs, 0, 0, color='none')
a2.set_xticks(x)
a2.set_xticklabels(F.tick, fontsize=10)
a2.set_ylim(0.3, 1.02)
a2.set_xlabel('Dataset')
a2.set_ylabel('Directed F1 (best base learner)')
a2.text(0.5, -0.32, '(b)', transform=a2.transAxes, ha='center', va='top', fontsize=12)
h1, l1 = a1.get_legend_handles_labels()
h2, l2 = a2.get_legend_handles_labels()
fig.legend(h1 + h2, l1 + l2, loc='upper center', ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.1), columnspacing=1.2, handletextpad=0.4)
fig.tight_layout(w_pad=3)
fig.savefig(f'{O}/fig_failure_modes.pdf', bbox_inches='tight')
fig.savefig(f'{O}/fig_failure_modes.png', dpi=200, bbox_inches='tight')
