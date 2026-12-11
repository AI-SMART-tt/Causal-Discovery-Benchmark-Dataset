import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = next((p for p in _Path(__file__).resolve().parents if (p / 'src').is_dir()))
_os.chdir(_ROOT)
_sys.path.insert(0, str(_ROOT / 'src'))
for _d in ('tables', 'figures', 'latex', 'tmp'):
    (_ROOT / 'output' / _d).mkdir(parents=True, exist_ok=True)
import sys, json, itertools
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
for f in ['/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf', '/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf']:
    try:
        fm.fontManager.addfont(f)
    except Exception:
        pass
T = pd.read_csv(sys.argv[1])
PRI = Path(sys.argv[2])
O = Path(sys.argv[3])
O.mkdir(parents=True, exist_ok=True)
C = {'blue': '#4C78A8', 'orange': '#F58518', 'green': '#54A24B', 'gray': '#8C8C8C', 'dark': '#2F2F2F', 'negative': '#D95F02', 'light': '#BDBDBD'}
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Liberation Serif', 'DejaVu Serif'], 'mathtext.fontset': 'stix', 'font.size': 12, 'axes.labelsize': 12.5, 'xtick.labelsize': 10.5, 'ytick.labelsize': 10.5, 'legend.fontsize': 10.5, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': False, 'axes.linewidth': 0.7})

def panel(ax, s, y=-0.2):
    ax.text(0.5, y, f'({s})', transform=ax.transAxes, fontsize=12, fontweight='bold', va='top', ha='center', clip_on=False)
NAME = {'asia': 'Asia', 'cancer': 'Cancer', 'earthquake': 'Earthquake', 'survey': 'Survey', 'sachs': 'Sachs', 'child': 'Child', 'insurance': 'Insurance', 'alarm': 'Alarm', 'mildew': 'Mildew', 'cancer_paper_repo': 'Cancer', 'asia_paper_repo': 'Asia', 'child_paper_repo': 'Child', 'earthquake_paper_repo': 'Earthquake', 'survey_paper_repo': 'Survey', 'insurance_paper_repo': 'Insurance', 'covid_paper_repo': 'COVID', 'alzheimers_paper_repo': "Alzheimer's", 'neuropathic_paper_repo': 'Neuropathic', 'asia_m': 'Asia-M', 'neuropathic_observable_c6c7': 'Neuropathic C6–C7'}
T['fam'] = np.where(T.collection == 'bnlearn', 'BN', 'LG')
T['lab'] = T.fam + ':' + T.dataset.map(NAME)
FAMC = {'BN': C['blue'], 'LG': C['green']}

def agreement(o1, o2):
    p1 = {v: i for i, v in enumerate(o1)}
    p2 = {v: i for i, v in enumerate(o2)}
    nodes = list(p1)
    pairs = list(itertools.combinations(nodes, 2))
    return np.mean([(p1[a] < p1[b]) == (p2[a] < p2[b]) for a, b in pairs])
rows = []
for _, r in T.iterrows():
    files = sorted((PRI / r.collection / r.dataset).glob('gpt-5.4-mini__blind_full__perm*.json'))
    recs = [json.loads(f.read_text(encoding='utf-8')) for f in files]
    ag = [agreement(a['ordered_nodes'], b['ordered_nodes']) for a, b in itertools.combinations(recs, 2)]
    acc = [x['direct_edge_accuracy'] for x in recs]
    rows.append(dict(dataset=r.dataset, k=len(recs), agree_mean=np.mean(ag), agree_min=np.min(ag), agree_max=np.max(ag), acc_min=np.min(acc), acc_max=np.max(acc), acc_range=np.max(acc) - np.min(acc)))
S = pd.DataFrame(rows)
T = T.merge(S, on='dataset')
T.to_csv(O / 'T22_prompt_protocols_listing_stability.csv', index=False)
PROT = [('original', 'Named (file)'), ('named_full_first', 'Named (random)'), ('blind_full_first', 'Single'), ('blind_full_cons', 'Consensus'), ('blind_names_cons', 'Names only'), ('anon_full_cons', 'Anonymized')]
T['stratum'] = np.where(~T.recognized, 2, np.where(T.coverage >= 0.5, 0, 1))
M = T.sort_values(['fam', 'coverage', 'lab'], ascending=[True, False, True]).reset_index(drop=True)
err = (1 - M[[k for k, _ in PROT]].clip(0, 1).to_numpy()) * 100
fig = plt.figure(figsize=(8.8, 6.35))
gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 0.28], wspace=0.18)
ax = fig.add_subplot(gs[0, 0])
ab = fig.add_subplot(gs[0, 1])
bounds = np.array([0, 0.5, 1, 2.5, 5, 10, 20, 40, 70], float)
cmap = ListedColormap(['#F7F7F7', '#E7F0F2', '#CFE3E8', '#A7CBD6', '#F0D58B', '#E8A35B', '#C85A4A', '#7F2E2E'])
im = ax.imshow(err, aspect='auto', cmap=cmap, norm=BoundaryNorm(bounds, cmap.N, clip=True))
ax.set_xticks(range(len(PROT)))
ax.set_xticklabels([l for _, l in PROT], rotation=35, ha='right')
y = np.arange(len(M))
ax.set_yticks(y)
ax.set_yticklabels(M.lab, fontsize=9.5)
for t, fam in zip(ax.get_yticklabels(), M.fam):
    t.set_color(FAMC[fam])
ax.tick_params(axis='y', length=0, pad=2)
ax.set_xticks(np.arange(-0.5, len(PROT), 1), minor=True)
ax.set_yticks(np.arange(-0.5, len(M), 1), minor=True)
ax.grid(which='minor', color='white', linewidth=0.45)
ax.tick_params(which='minor', bottom=False, left=False)
ax.axvline(1.5, color=C['dark'], lw=0.8, ls=':')
for i, row in enumerate(err):
    for j, v in enumerate(row):
        if v < 2.5:
            continue
        ax.text(j, i, f'{v:.0f}' if v >= 10 else f'{v:.1f}', ha='center', va='center', fontsize=10, color='white' if v >= 20 else C['dark'], fontweight='bold' if v >= 20 else 'normal')
cut = int((M.fam == 'BN').sum())
ax.axhline(cut - 0.5, color=C['dark'], lw=0.75)
ab.axhline(cut - 0.5, color=C['dark'], lw=0.75)
cb = fig.colorbar(im, ax=ax, boundaries=bounds, ticks=bounds, fraction=0.032, pad=0.012)
cb.ax.set_title('Error\n(%)', fontsize=10.5, pad=7)
cb.ax.set_yticklabels(['0', '0.5', '1', '2.5', '5', '10', '20', '40', '70'])
ax.set_xlabel('Prompt protocol')
ax.set_ylabel('Dataset')
SC = {0: C['negative'], 1: C['orange'], 2: C['gray']}
cov = M.coverage.to_numpy() * 100
ab.barh(y, cov, color=[SC[s] for s in M.stratum], alpha=0.84)
for yi, v, s in zip(y, cov, M.stratum):
    ab.text(v + 1.5, yi, 'n.r.' if s == 2 else f'{v:.0f}', va='center', ha='left', fontsize=9.5, color=C['dark'])
ab.set_xlim(0, 118)
ab.set_xticks([0, 50, 100])
ab.set_ylim(len(M) - 0.5, -0.5)
ab.set_yticks(y)
ab.set_yticklabels([])
ab.set_xlabel('True edges recalled (%)')
ab.set_ylabel('')
ab.legend(handles=[Patch(color=SC[0], label='Recalled $\\geq$50%'), Patch(color=SC[1], label='Recalled <50%'), Patch(color=SC[2], label='Not recognized')], frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=1, fontsize=9, handlelength=1.0)
panel(ax, 'a', -0.2)
panel(ab, 'b', -0.2)
fig.subplots_adjust(left=0.17, right=0.97, top=0.93, bottom=0.12)
fig.savefig(O / 'fig_prompt_protocol_heatmap.pdf', bbox_inches='tight')
fig.savefig(O / 'fig_prompt_protocol_heatmap.png', dpi=200, bbox_inches='tight')
plt.close(fig)
fig = plt.figure(figsize=(8.8, 9.2))
gs = fig.add_gridspec(2, 2, height_ratios=[0.8, 1.0], hspace=0.42, wspace=0.38)
a = fig.add_subplot(gs[0, :])
b = fig.add_subplot(gs[1, 0])
c = fig.add_subplot(gs[1, 1])
rng = np.random.default_rng(3)
for j, (k, _) in enumerate(PROT):
    for off, fam in [(-0.17, 'BN'), (0.17, 'LG')]:
        v = T[T.fam == fam][k].to_numpy()
        pos = j + off
        vp = a.violinplot([v], positions=[pos], widths=0.3, showextrema=False)
        for body in vp['bodies']:
            body.set_facecolor(FAMC[fam])
            body.set_alpha(0.3)
            body.set_edgecolor('none')
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        a.plot([pos, pos], [q1, q3], color=FAMC[fam], lw=2.2)
        a.scatter([pos], [med], s=18, color='white', edgecolor=FAMC[fam], zorder=4)
        a.scatter(pos + rng.uniform(-0.05, 0.05, len(v)), v, s=7, color=FAMC[fam], alpha=0.45, linewidth=0, zorder=3)
a.set_xticks(range(len(PROT)))
a.set_xticklabels([l for _, l in PROT])
a.set_ylim(0.5, 1.03)
a.set_ylabel('Order edge accuracy')
a.set_xlabel('Prompt protocol')
a.legend(handles=[Line2D([], [], marker='o', ls='', color=FAMC['BN'], label='BNLearn'), Line2D([], [], marker='o', ls='', color=FAMC['LG'], label='LLM-Graphs')], frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2)
panel(a, 'a', -0.24)
B = T.sort_values('agree_mean').reset_index(drop=True)
yy = np.arange(len(B))
for yi, (_, r) in zip(yy, B.iterrows()):
    b.plot([r.agree_min, r.agree_max], [yi, yi], color=FAMC[r.fam], lw=1.1, alpha=0.85)
    b.scatter(r.agree_mean, yi, s=18, color=FAMC[r.fam], zorder=3)
b.set_yticks(yy)
b.set_yticklabels(B.lab, fontsize=9.2)
for t, fam in zip(b.get_yticklabels(), B.fam):
    t.set_color(FAMC[fam])
b.set_xlim(0.5, 1.01)
b.set_xlabel('Pairwise agreement across listings')
b.set_ylabel('Dataset')
panel(b, 'b', -0.15)
for fam, mk in [('BN', 'o'), ('LG', 's')]:
    s = T[T.fam == fam]
    c.scatter(s.agree_mean, s.acc_range, s=14 + s.nodes * 2.2, marker=mk, color=FAMC[fam], alpha=0.8, edgecolor='white', linewidth=0.5, label='BNLearn' if fam == 'BN' else 'LLM-Graphs')
for _, r in T[T.acc_range >= 0.15].iterrows():
    c.text(r.agree_mean + 0.004, r.acc_range + 0.02, NAME[r.dataset], fontsize=9.5)
c.axvline(0.9, color=C['gray'], lw=0.8, ls='--')
c.axhline(0.15, color=C['gray'], lw=0.8, ls='--')
c.set_xlim(0.78, 1.01)
c.set_ylim(-0.03, 0.95)
c.set_xlabel('Mean agreement across listings')
c.set_ylabel('Order edge accuracy range')
c.legend(frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=10)
panel(c, 'c', -0.15)
fig.subplots_adjust(left=0.17, right=0.985, top=0.96, bottom=0.07)
fig.savefig(O / 'fig_prompt_robustness.pdf', bbox_inches='tight')
fig.savefig(O / 'fig_prompt_robustness.png', dpi=200, bbox_inches='tight')
plt.close(fig)
print(S.round(3).to_string())
