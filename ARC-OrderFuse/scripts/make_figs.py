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
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.labelsize': 10.5, 'xtick.labelsize': 9.5, 'ytick.labelsize': 9.5, 'legend.fontsize': 9.5, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.8, 'xtick.major.width': 0.8, 'ytick.major.width': 0.8, 'axes.grid': False, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 300})
COL = {'data': '#7a7a78', 'soft': '#eb6834', 'hard': '#e87ba4', 'arc_orig': '#eda100', 'arc': '#2a78d6', 'cpdag': '#1baf7a', 'mec': '#1baf7a', 'oracle': '#2b2b2a'}

def panel_label(ax, s, y=-0.27):
    ax.text(0.5, y, s, transform=ax.transAxes, ha='center', va='top', fontsize=11)

def top_legend(fig, handles, labels, ncol, y=0.995):
    fig.legend(handles, labels, loc='upper center', ncol=ncol, frameon=False, bbox_to_anchor=(0.5, y), columnspacing=1.4, handlelength=2.2)

def save(fig, name):
    fig.savefig(f'{O}/{name}.pdf', bbox_inches='tight')
    fig.savefig(f'{O}/{name}.png', bbox_inches='tight', dpi=200)
    plt.close(fig)
T3 = pd.read_csv(f'{T}/T3_corruption_sweep.csv')
series = [('soft', 'Hard / Soft / Conflict-aware', COL['soft'], 's', '-'), ('arc', 'ARC', COL['arc'], 'o', '-'), ('order_on_cpdag', 'Order on CPDAG', COL['cpdag'], '^', '--'), ('mec_consistent', 'Class-consistent', COL['mec'], 'v', ':')]
fig, axes = plt.subplots(2, 2, figsize=(9.2, 7.4))
axes = axes.ravel()
for ax, scope, lab in zip(axes[:3], ['all', 'large (>=20 nodes)', 'small (<20 nodes)'], ['(a) All graphs', '(b) Graphs with at least 20 nodes', '(c) Graphs with fewer than 20 nodes']):
    d = T3[T3.scope == scope]
    base = d[d.method == 'data'].f1.mean()
    h0 = ax.axhline(base, color=COL['data'], lw=1.4, ls=(0, (4, 2)), label='Data only')
    hs = [h0]
    for m, l, c, mk, ls in series:
        g = d[d.method == m].sort_values('prior_edge_acc')
        ax.fill_between(g.prior_edge_acc, g.ci_lo, g.ci_hi, color=c, alpha=0.1, lw=0)
        hs.append(ax.plot(g.prior_edge_acc, g.f1, color=c, marker=mk, ms=5.5, lw=1.8, ls=ls, mec='white', mew=0.8, label=l)[0])
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.02, 0.95)
    ax.set_xlabel('Edge accuracy of the supplied order')
    ax.set_ylabel('Directed F1')
    panel_label(ax, lab)
ax = axes[3]
d = T3[T3.scope == 'all']
for m, l, c, mk, ls in series:
    g = d[d.method == m].sort_values('prior_edge_acc')
    ax.plot(g.prior_edge_acc, g.below_data_only_rate, color=c, marker=mk, ms=5.5, lw=1.8, ls=ls, mec='white', mew=0.8)
ax.set_xlim(-0.03, 1.03)
ax.set_ylim(-0.02, 1.0)
ax.set_xlabel('Edge accuracy of the supplied order')
ax.set_ylabel('Share of runs below data-only F1')
panel_label(ax, '(d) Negative-transfer rate')
top_legend(fig, hs, [h.get_label() for h in hs], 5)
fig.tight_layout(rect=(0, 0, 1, 0.955), h_pad=3.2, w_pad=2.0)
save(fig, 'fig_prior_corruption')
C12 = pd.read_csv(f'{T}/T12_vote_calibration.csv')
G = pd.read_csv(f'{T}/T3b_gate_response_to_corruption.csv')
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9))
ax = axes[0]
x = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
h_ref = ax.plot([0, 1], [0.5, 1.0], color=COL['data'], lw=1.2, ls=(0, (4, 2)), label='Calibrated reference')[0]
h_hc = ax.plot(x, C12[(C12.source == 'hc') & (C12.graph_size == 'all')].accuracy, color=COL['arc'], marker='o', ms=6, lw=1.8, mec='white', mew=0.8, label='Score-based bootstrap (HC-BIC)')[0]
h_pc = ax.plot(x, C12[(C12.source == 'pc') & (C12.graph_size == 'all')].accuracy, color=COL['soft'], marker='s', ms=6, lw=1.8, mec='white', mew=0.8, label='Constraint-based bootstrap (PC)')[0]
ax.set_xlim(0, 1)
ax.set_ylim(0.45, 1.0)
ax.set_xlabel('Orientation stability |x| over bootstrap resamples')
ax.set_ylabel('Share of correct orientations')
panel_label(ax, '(a) Calibration of data votes', y=-0.3)
ax.legend(handles=[h_hc, h_pc, h_ref], loc='upper center', bbox_to_anchor=(0.5, 1.3), ncol=1, frameon=False)
ax = axes[1]
hl = ax.plot(G[G['size'] == 'large'].prior_edge_acc, G[G['size'] == 'large'].rel_llm, color=COL['arc'], marker='o', ms=6, lw=1.8, mec='white', mew=0.8, label='Graphs with at least 20 nodes')[0]
hsml = ax.plot(G[G['size'] == 'small'].prior_edge_acc, G[G['size'] == 'small'].rel_llm, color=COL['cpdag'], marker='^', ms=6, lw=1.8, mec='white', mew=0.8, label='Graphs with fewer than 20 nodes')[0]
hd = ax.axhline(0.8, color=COL['data'], lw=1.2, ls=(0, (4, 2)), label='Default reliability')
ax.set_xlim(-0.03, 1.03)
ax.set_ylim(0.45, 1.0)
ax.set_xlabel('Edge accuracy of the supplied order')
ax.set_ylabel('Estimated reliability of the order source')
panel_label(ax, '(b) Response of the estimated reliability', y=-0.3)
ax.legend(handles=[hl, hsml, hd], loc='upper center', bbox_to_anchor=(0.5, 1.3), ncol=1, frameon=False)
fig.tight_layout(w_pad=2.5)
save(fig, 'fig_calibration_gate')
T1 = pd.read_csv(f'{T}/T1_main_f1_ci.csv')
meths = [('data', 'Data only', COL['data']), ('hard', 'Hard', COL['hard']), ('soft', 'Soft', COL['soft']), ('conflict', 'Conflict-aware', COL['arc_orig']), ('arc', 'ARC', COL['arc']), ('oracle', 'OracleOrder', COL['oracle'])]
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.7), sharey=True)
for ax, fam, lab in zip(axes, ['BNLearn', 'LLM-Graphs'], ['(a) BNLearn', '(b) LLM-Graphs']):
    for j, lr in enumerate(['PC', 'GES', 'HC-BIC']):
        for i, (m, l, c) in enumerate(meths):
            r = T1[(T1.family == fam) & (T1.learner == lr) & (T1.method == m)].iloc[0]
            xpos = j + (i - 2.5) * 0.14
            ax.bar(xpos, r.f1, width=0.12, color=c, edgecolor='white', linewidth=0.6, label=l if j == 0 else None)
            ax.errorbar(xpos, r.f1, yerr=[[r.f1 - r.ci_lo], [r.ci_hi - r.f1]], color='#2b2b2a', lw=0.9, capsize=1.8)
    ax.set_xticks(range(3))
    ax.set_xticklabels(['PC', 'GES', 'HC-BIC'])
    ax.set_ylim(0, 1.02)
    ax.set_xlabel('Base learner')
    panel_label(ax, lab, y=-0.22)
axes[0].set_ylabel('Directed F1')
axes[1].tick_params(labelleft=True)
h, l = axes[0].get_legend_handles_labels()
top_legend(fig, h, l, 6, y=1.0)
fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=2.0)
save(fig, 'fig_main_comparison')
T5 = pd.read_csv(f'{T}/T5_dataset_level.csv')
NAME = {'alzheimers_paper_repo': "Alzheimer's", 'asia_m': 'Asia-M', 'asia_paper_repo': 'Asia', 'cancer_paper_repo': 'Cancer', 'child_paper_repo': 'Child', 'covid_paper_repo': 'COVID', 'earthquake_paper_repo': 'Earthquake', 'insurance_paper_repo': 'Insurance', 'neuropathic_observable_c6c7': 'Neuropathic C6-C7', 'neuropathic_paper_repo': 'Neuropathic', 'survey_paper_repo': 'Survey'}
T5['label'] = np.where(T5.family == 'BNLearn', 'BN: ', 'LG: ') + T5.dataset.map(lambda x: NAME.get(x, x.capitalize()))
T5 = T5.sort_values('arc').reset_index(drop=True)
fig, axes = plt.subplots(1, 2, figsize=(9.6, 5.6), gridspec_kw={'width_ratios': [1.25, 1]})
ax = axes[0]
y = np.arange(len(T5))
ax.hlines(y, T5.data, T5.oracle, color='#d9d8d3', lw=1.2, zorder=1)
hs = [ax.scatter(T5.data, y, s=30, color=COL['data'], marker='D', zorder=2, label='Data only'), ax.scatter(T5.soft, y, s=34, color=COL['soft'], marker='s', zorder=3, edgecolor='white', lw=0.6, label='Soft'), ax.scatter(T5.arc, y, s=40, color=COL['arc'], marker='o', zorder=4, edgecolor='white', lw=0.6, label='ARC'), ax.scatter(T5.oracle, y, s=30, color=COL['oracle'], marker='|', zorder=2, label='OracleOrder')]
ax.set_yticks(y)
ax.set_yticklabels(T5.label)
ax.set_xlim(0.15, 1.02)
ax.set_xlabel('Directed F1')
ax.set_ylabel('Dataset')
panel_label(ax, '(a) Dataset-level directed F1', y=-0.13)
ax = axes[1]
d = T5.arc - T5.soft
ax.axhline(0, color=COL['data'], lw=1.0, ls=(0, (4, 2)))
for fam, mk in [('BNLearn', 'o'), ('LLM-Graphs', '^')]:
    q = T5[T5.family == fam]
    ax.scatter(q.prior_edge_acc, q.arc - q.soft, s=46, color='#4a4a48', marker=mk, edgecolor='white', lw=0.7)
for _, r in T5.iterrows():
    if abs(r.arc - r.soft) > 0.045:
        ax.annotate(r.label, (r.prior_edge_acc, r.arc - r.soft), textcoords='offset points', xytext=(6, 4), fontsize=8.5, color='#3a3a38')
from matplotlib.lines import Line2D
h2 = [Line2D([], [], marker='o', ls='', color='#4a4a48', mec='white', ms=7, label='BNLearn graph'), Line2D([], [], marker='^', ls='', color='#4a4a48', mec='white', ms=7, label='LLM-Graphs graph')]
ax.set_xlabel('Edge accuracy of the LLM order prior')
ax.set_ylabel('ARC minus Soft, directed F1')
ax.set_xlim(0.74, 1.02)
panel_label(ax, '(b) Gate effect versus prior accuracy', y=-0.13)
top_legend(fig, hs + h2, [h.get_label() for h in hs + h2], 6)
fig.tight_layout(rect=(0, 0, 1, 0.955), w_pad=2.2)
save(fig, 'fig_dataset_level')
T6 = pd.read_csv(f'{T}/T6_sample_size.csv')
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.7), sharey=True)
ss = [('data', 'Data only', COL['data'], 'D', (0, (4, 2))), ('hard', 'Hard', COL['hard'], 'v', '-'), ('soft', 'Soft', COL['soft'], 's', '-'), ('arc', 'ARC', COL['arc'], 'o', '-'), ('oracle', 'OracleOrder', COL['oracle'], '|', ':')]
for ax, fam, lab in zip(axes, ['BNLearn', 'LLM-Graphs'], ['(a) BNLearn', '(b) LLM-Graphs']):
    d = T6[T6.family == fam]
    for m, l, c, mk, ls in ss:
        ax.plot(range(len(d)), d[m], color=c, marker=mk, ms=5.5, lw=1.7, ls=ls, mec='white' if mk != '|' else c, mew=0.8, label=l)
    ax.set_xticks(range(len(d)))
    ax.set_xticklabels([f'{int(v):,}' for v in d.n])
    ax.set_xlabel('Sample size n')
    ax.set_ylim(0.2, 1.0)
    panel_label(ax, lab, y=-0.22)
axes[0].set_ylabel('Directed F1')
axes[1].tick_params(labelleft=True)
h, l = axes[0].get_legend_handles_labels()
top_legend(fig, h, l, 5, y=1.0)
fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=2.0)
save(fig, 'fig_sample_size')
RK = pd.read_csv(f'{T}/T20_rank_diagnostic.csv').sort_values('mean_rank', ascending=False).reset_index(drop=True)

def kind(a):
    return 'oracle' if 'Oracle' in a else 'arc' if 'ARC' in a else 'soft' if 'Soft' in a else 'hard' if 'Hard' in a else 'arc_orig' if 'Conflict' in a else 'data'
fig, ax = plt.subplots(figsize=(6.6, 5.6))
y = np.arange(len(RK))
seen = {}
NAMES = {'oracle': 'OracleOrder', 'arc': 'ARC', 'soft': 'Soft', 'hard': 'Hard', 'arc_orig': 'Conflict-aware', 'data': 'Data only'}
MK = {'oracle': '|', 'arc': 'o', 'soft': 's', 'hard': 'v', 'arc_orig': '^', 'data': 'D'}
for i, r in RK.iterrows():
    kd = kind(r.algorithm)
    ax.hlines(i, r.rank_lo, r.rank_hi, color=COL[kd], lw=1.6)
    h = ax.scatter(r.mean_rank, i, s=42, color=COL[kd], marker=MK[kd], zorder=3, edgecolor='white' if MK[kd] != '|' else COL[kd], lw=0.7)
    seen.setdefault(kd, h)
ax.set_yticks(y)
ax.set_yticklabels(RK.algorithm)
ax.set_xlabel('Mean rank over 20 dataset blocks (lower is better)')
ax.set_ylabel('Base learner and rule')
ax.set_xlim(1, 18)
order = ['data', 'hard', 'soft', 'arc_orig', 'arc', 'oracle']
top_legend(fig, [seen[k] for k in order], [NAMES[k] for k in order], 3, y=1.0)
fig.tight_layout(rect=(0, 0, 1, 0.92))
save(fig, 'fig_rank_diagnostic')
AU = pd.read_csv(f'{T}/T11b_gate_audit_by_dataset.csv')
AU['label'] = np.where(AU.family == 'BNLearn', 'BN: ', 'LG: ') + AU.dataset.map(lambda x: NAME.get(x, x.capitalize()))
AU = AU.sort_values('conflicts').reset_index(drop=True)
fig, axes = plt.subplots(1, 3, figsize=(11.2, 5.4), gridspec_kw={'width_ratios': [1.15, 1, 1]})
y = np.arange(len(AU))
ax = axes[0]
h1 = ax.barh(y, AU.llm_wins, color=COL['arc'], edgecolor='white', lw=0.6, label='Resolved for the order')
h2 = ax.barh(y, AU.data_wins, left=AU.llm_wins, color=COL['soft'], edgecolor='white', lw=0.6, label='Resolved for the data')
h3 = ax.barh(y, AU.abstain, left=AU.llm_wins + AU.data_wins, color=COL['data'], edgecolor='white', lw=0.6, label='Left undirected')
ax.set_yticks(y)
ax.set_yticklabels(AU.label)
ax.set_xlabel('Candidate edges per run')
ax.set_ylabel('Dataset')
panel_label(ax, '(a) Order-data conflicts and abstentions', y=-0.13)
ax = axes[1]
ax.hlines(y, AU.rel_llm, AU.prior_edge_acc, color='#d9d8d3', lw=1.2)
h4 = ax.scatter(AU.prior_edge_acc, y, s=34, color=COL['oracle'], marker='|', label='Edge accuracy of the order')
h5 = ax.scatter(AU.rel_llm, y, s=38, color=COL['arc'], edgecolor='white', lw=0.6, label='Estimated order reliability')
ax.set_yticks(y)
ax.set_yticklabels([])
ax.set_xlim(0.45, 1.02)
ax.set_xlabel('Reliability of the order source')
panel_label(ax, '(b) Estimated and realized order reliability', y=-0.13)
ax = axes[2]
h6 = ax.scatter(AU.rel_pc, y, s=38, color=COL['cpdag'], marker='^', edgecolor='white', lw=0.6, label='Estimated PC-vote reliability')
ax.axvline(0.75, color=COL['data'], lw=1.0, ls=(0, (4, 2)))
ax.set_yticks(y)
ax.set_yticklabels([])
ax.set_xlim(0.45, 1.02)
ax.set_xlabel('Reliability of PC orientation votes')
panel_label(ax, '(c) Estimated reliability of PC votes', y=-0.13)
top_legend(fig, [h1, h2, h3, h4, h5, h6], [h.get_label() for h in [h1, h2, h3, h4, h5, h6]], 3)
fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=1.6)
save(fig, 'fig_gate_audit')
PB = pd.read_csv(f'{T}/T16_prior_protocols_by_dataset.csv')
PB['label'] = np.where(PB.family == 'BNLearn', 'BN: ', 'LG: ') + PB.dataset.map(lambda x: NAME.get(x, x.capitalize()))
PB = PB.sort_values(['coverage', 'blind_full_cons']).reset_index(drop=True)
y = np.arange(len(PB))
fig, axes = plt.subplots(1, 2, figsize=(9.8, 5.6), gridspec_kw={'width_ratios': [1.5, 1]})
ax = axes[0]
ax.hlines(y, PB.blind_full_min, PB[['blind_full_cons', 'original']].max(axis=1), color='#d9d8d3', lw=1.2)
hs = [ax.scatter(PB.original, y, s=34, color=COL['data'], marker='D', label='Original prompt'), ax.scatter(PB.blind_full_min, y, s=30, color=COL['soft'], marker='v', edgecolor='white', lw=0.5, label='De-identified, worst permutation'), ax.scatter(PB.blind_full_cons, y, s=42, color=COL['arc'], marker='o', edgecolor='white', lw=0.6, label='De-identified, consensus'), ax.scatter(PB.anon_full_cons, y, s=34, color=COL['cpdag'], marker='^', edgecolor='white', lw=0.6, label='Anonymized identifiers, consensus')]
ax.set_yticks(y)
ax.set_yticklabels(PB.label)
ax.set_xlim(0.05, 1.03)
ax.set_xlabel('Edge accuracy of the elicited order')
ax.set_ylabel('Dataset')
panel_label(ax, '(a) Order accuracy by prompt protocol', y=-0.13)
ax = axes[1]
ax.barh(y, PB.coverage, color=np.where(PB.recognized, COL['arc_orig'], COL['data']), edgecolor='white', lw=0.6)
from matplotlib.patches import Patch
hs2 = [Patch(color=COL['arc_orig'], label='Self-reported recognition')]
ax.set_yticks(y)
ax.set_yticklabels([])
ax.set_xlim(0, 1.03)
ax.set_xlabel('Share of true edges recalled in the probe')
panel_label(ax, '(b) Memorization probe', y=-0.13)
top_legend(fig, hs + hs2, [h.get_label() for h in hs + hs2], 3)
fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=1.6)
save(fig, 'fig_prior_protocols')
print('figures written')
