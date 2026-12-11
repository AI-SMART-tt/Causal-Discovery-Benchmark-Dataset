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
    try:
        fm.fontManager.addfont(f)
    except Exception:
        pass
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Liberation Serif', 'DejaVu Serif'], 'mathtext.fontset': 'stix', 'font.size': 12, 'axes.labelsize': 12.5, 'xtick.labelsize': 11, 'ytick.labelsize': 11, 'legend.fontsize': 11, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': False, 'axes.linewidth': 0.7})
M = pd.read_csv(sys.argv[1], low_memory=False)
O = Path(sys.argv[2])
O.mkdir(parents=True, exist_ok=True)
M = M[M.variant == 'main']
M['fam'] = np.where(M.collection == 'bnlearn', 'BNLearn', 'LLM-Graphs')
modes = [('data', 'Data only'), ('hard', 'Hard'), ('soft', 'Soft'), ('conflict', 'Conflict'), ('arc', 'ARC'), ('oracle', 'Oracle')]
G = M[M.method.isin([m for m, _ in modes])].groupby(['fam', 'method'])[['shd', 'missing_adj', 'extra_adj', 'reversed']].mean()
G['undirected'] = (G.shd - G.missing_adj - G.extra_adj - G.reversed).clip(lower=0)
G.round(3).to_csv(O / 'T2c_shd_components.csv')
comp = [('missing_adj', 'Missing adjacencies', '#9E9E9E'), ('extra_adj', 'Extra adjacencies', '#F28E2B'), ('reversed', 'Reversed edges', '#E15759'), ('undirected', 'Undirected edges', '#9DC3E6')]
fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.9))
for ax, fam, lab in zip(axes, ['BNLearn', 'LLM-Graphs'], ['a', 'b']):
    x = np.arange(len(modes))
    bottom = np.zeros(len(modes))
    for k, name, col in comp:
        v = np.array([G.loc[(fam, m), k] for m, _ in modes])
        ax.bar(x, v, bottom=bottom, color=col, width=0.68, edgecolor='white', linewidth=0.6, label=name)
        bottom += v
    for xi, tot in zip(x, bottom):
        ax.text(xi, tot + 0.15, f'{tot:.1f}', ha='center', va='bottom', fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in modes], rotation=30, ha='right')
    ax.set_ylabel('Mean SHD component count')
    ax.set_xlabel('Mode')
    ax.set_ylim(0, bottom.max() * 1.12)
    ax.text(0.5, -0.42, f'({lab})', transform=ax.transAxes, fontsize=12, fontweight='bold', ha='center', va='top')
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc='upper center', ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.04), handlelength=1.2, columnspacing=1.2)
fig.subplots_adjust(left=0.08, right=0.99, top=0.88, bottom=0.27, wspace=0.28)
fig.savefig(O / 'figure_error_decomposition_panel.pdf', bbox_inches='tight')
fig.savefig(O / 'figure_error_decomposition_panel.png', dpi=200, bbox_inches='tight')
print(G.round(3))
