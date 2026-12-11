import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = next((p for p in _Path(__file__).resolve().parents if (p / 'src').is_dir()))
_os.chdir(_ROOT)
_sys.path.insert(0, str(_ROOT / 'src'))
for _d in ('tables', 'figures', 'latex', 'tmp'):
    (_ROOT / 'output' / _d).mkdir(parents=True, exist_ok=True)
import sys, json, csv, glob, collections, numpy as np, pandas as pd
import baseline as B, prior as P
from pathlib import Path
T = 'output/tables'
E = _os.environ.get('ARC_RESULTS', 'results')
X = 'results/extras'
O = Path('output/latex')
BL = Path('priors/blind')
CODE = Path('.')
f3 = lambda v: f'{v:.3f}'

def sg(v):
    return f'{v:+.3f}'

def write(name, lines):
    (O / f'{name}.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')
NAME = {'alzheimers_paper_repo': "Alzheimer's", 'asia_m': 'Asia-M', 'asia_paper_repo': 'Asia', 'cancer_paper_repo': 'Cancer', 'child_paper_repo': 'Child', 'covid_paper_repo': 'COVID', 'earthquake_paper_repo': 'Earthquake', 'insurance_paper_repo': 'Insurance', 'neuropathic_observable_c6c7': 'Neuropathic C6--C7', 'neuropathic_paper_repo': 'Neuropathic', 'survey_paper_repo': 'Survey'}
nm = lambda d: NAME.get(d, d.capitalize())
M = pd.read_csv(f'{E}/results_main.csv', low_memory=False)
C = pd.read_csv(f'{E}/results_corruption.csv', low_memory=False)
R = pd.read_csv(f'{E}/results_priors.csv', low_memory=False)
FAM = {'bnlearn': 'BNLearn', 'llm_causal_order_graphs': 'LLM-Graphs'}
BASE = {'pc_cl': 'PC', 'ges_cl': 'GES', 'hc_bic_lite': 'HC-BIC'}
for d in (M, C, R):
    d['family'] = d.collection.map(FAM)
    d['learner'] = d.base.map(BASE)
m = M[M.variant == 'main']
T1 = pd.read_csv(f'{T}/T1_main_f1_ci.csv')
get = lambda fam, lr, meth: T1[(T1.family == fam) & (T1.learner == lr) & (T1.method == meth)].iloc[0]
NUM = {}
L = []
for fam in ['BNLearn', 'LLM-Graphs']:
    for i, lr in enumerate(['PC', 'GES', 'HC-BIC']):
        d, o = (get(fam, lr, 'data'), get(fam, lr, 'oracle'))
        L.append((f'\\multirow{{3}}{{*}}{{{fam}}}' if i == 0 else '') + f' & {lr} & {f3(d.f1)} & {f3(o.f1)} & {sg(o.f1 - d.f1)} & {d.shd:.3f} & {o.shd:.3f} & {sg(d.shd - o.shd)} \\\\')
    if fam == 'BNLearn':
        L.append('\\midrule')
write('oracle_summary', L)
L = []
meths = ['data', 'hard', 'soft', 'conflict', 'arc_orig', 'arc', 'oracle']
for fam in ['BNLearn', 'LLM-Graphs']:
    for i, lr in enumerate(['PC', 'GES', 'HC-BIC']):
        cells = []
        best = max((get(fam, lr, x).f1 for x in meths[1:-1]))
        for x in meths:
            r = get(fam, lr, x)
            val = f3(r.f1)
            if x in meths[1:-1] and abs(r.f1 - best) < 0.0005:
                val = f'\\textbf{{{val}}}'
            cells.append(f'\\makecell{{{val}\\\\\\ci{{{r.ci_lo:.3f}, {r.ci_hi:.3f}}}}}')
        L.append((f'\\multirow{{3}}{{=}}{{{fam}}}' if i == 0 else '') + f' & {lr} & ' + ' & '.join(cells) + ' \\\\')
    if fam == 'BNLearn':
        L.append('\\midrule')
write('main_results', L)
T9 = pd.read_csv(f'{T}/T9_paired_tests.csv')
lab = {'arc - data': 'ARC $-$ Data-only', 'arc - soft': 'ARC $-$ Soft', 'arc - hard': 'ARC $-$ Hard', 'arc - conflict': 'ARC $-$ Conflict-aware', 'arc - arc_orig': 'ARC $-$ ARC-F', 'soft - data': 'Soft $-$ Data-only', 'oracle - arc': 'OracleOrder $-$ ARC'}
L = []
for lr in ['PC', 'GES', 'HC-BIC', 'all']:
    sub = T9[T9.learner == lr]
    for i, (_, r) in enumerate(sub.iterrows()):
        p = '$<$0.001' if r.wilcoxon_p_datasets < 0.001 else f'{r.wilcoxon_p_datasets:.3f}'
        L.append((f"\\multirow{{7}}{{*}}{{{('All' if lr == 'all' else lr)}}}" if i == 0 else '') + f' & {lab[r.contrast]} & {sg(r.delta_f1_dataset_mean)} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] & {p} & {int(r.datasets_better)} / {int(r.datasets_worse)} & {int(r.runs_better)} / {int(r.runs_worse)} / {int(r.runs_equal)} \\\\')
    if lr != 'all':
        L.append('\\midrule')
write('paired_evidence', L)
T3 = pd.read_csv(f'{T}/T3_corruption_sweep.csv')
L = []
order_rho = ['0.0', '0.15', '0.3', '0.5', '0.75', '1.0', 'rev']
for scope, title in [('all', 'All graphs'), ('large (>=20 nodes)', 'Graphs with at least 20 nodes'), ('small (<20 nodes)', 'Graphs with fewer than 20 nodes')]:
    L.append(f'\\multicolumn{{9}}{{@{{}}l}}{{{title}}} \\\\')
    L.append('\\addlinespace[1pt]')
    for rho in order_rho:
        g = T3[(T3.scope == scope) & (T3.rho.astype(str) == rho)].set_index('method')
        vals = {k: g.loc[k].f1 for k in ['data', 'soft', 'arc', 'order_on_cpdag', 'mec_consistent']}
        best = max((v for k, v in vals.items() if k != 'data'))
        cell = lambda k: f'\\textbf{{{f3(vals[k])}}}' if abs(vals[k] - best) < 0.0005 else f3(vals[k])
        L.append(f"{g.loc['soft'].prior_edge_acc:.3f} & {f3(vals['data'])} & {cell('soft')} & {cell('arc')} & {cell('order_on_cpdag')} & {cell('mec_consistent')} & {g.loc['soft'].below_data_only_rate:.3f} & {g.loc['arc'].below_data_only_rate:.3f} & {g.loc['mec_consistent'].below_data_only_rate:.3f} \\\\")
    if scope != 'small (<20 nodes)':
        L.append('\\midrule')
write('corruption', L)
T4 = pd.read_csv(f'{T}/T4_ablation_sensitivity.csv').set_index('method')
a3 = T3[T3.scope == 'all']

def cor(meth, rho):
    g = a3[(a3.method == meth) & (a3.rho.astype(str) == rho)]
    return f3(g.f1.iloc[0]) if len(g) else '--'
rows = [('arc', 'ARC (full)'), ('arc_fixed_eta', 'Constant data support ($\\eta=0.62$) instead of bootstrap votes'), ('arc_no_update', 'No reliability estimation (defaults only)'), ('arc_estimate_all', 'Score-based votes estimated instead of calibrated'), ('arc_hc_only', 'Score-based votes only (no PC votes)'), ('arc_pc_only', 'PC votes only (no score-based votes)'), ('arc_no_support', 'Single consensus order (no pairwise support)'), ('arc_selfconf', 'Self-reported confidence as LLM default')]
L = [f"{l} & {f3(T4.loc[k, 'BNLearn'])} & {f3(T4.loc[k, 'LLM-Graphs'])} & {f3(T4.loc[k, 'All'])} & {cor(k, '0.5')} & {cor(k, '1.0')} & {cor(k, 'rev')} \\\\" for k, l in rows]
write('ablation', L)
L = []
for title, keys in [('Shrinkage strength $k$', [('arc_k1', '1'), ('arc_k2', '2'), ('arc', '4 (default)'), ('arc_k8', '8'), ('arc_k16', '16')]), ('Default reliability of PC votes $a^{0}_{\\mathrm{PC}}$', [('arc_a0.65', '0.65'), ('arc_a0.7', '0.70'), ('arc', '0.75 (default)'), ('arc_a0.8', '0.80'), ('arc_a0.85', '0.85')]), ('Default reliability of the LLM order $a^{0}_{\\mathrm{LLM}}$', [('arc_l0.65', '0.65'), ('arc_l0.7', '0.70'), ('arc_l0.75', '0.75'), ('arc', '0.80 (default)'), ('arc_l0.85', '0.85'), ('arc_l0.9', '0.90')]), ('Abstention half-width $\\delta$', [('arc_abst0', '0'), ('arc_abst0.02', '0.02'), ('arc', '0.05 (default)'), ('arc_abst0.1', '0.10')])]:
    L.append(f'\\multicolumn{{5}}{{@{{}}l}}{{{title}}} \\\\')
    L.append('\\addlinespace[1pt]')
    for k, l in keys:
        L.append(f"{l} & {f3(T4.loc[k, 'BNLearn'])} & {f3(T4.loc[k, 'LLM-Graphs'])} & {f3(T4.loc[k, 'All'])} & {T4.loc[k, 'SHD']:.3f} \\\\")
    L.append('\\midrule')
write('sensitivity', L[:-1])
C12 = pd.read_csv(f'{T}/T12_vote_calibration.csv')
L = []
for b in ['0.0-0.2', '0.2-0.4', '0.4-0.6', '0.6-0.8', '0.8-1.0']:
    h = C12[(C12.source == 'hc') & (C12.graph_size == 'all') & (C12.stability_bin == b)].iloc[0]
    p = C12[(C12.source == 'pc') & (C12.graph_size == 'all') & (C12.stability_bin == b)].iloc[0]
    lo, hi = b.split('-')
    L.append(f'{lo}--{hi} & {0.5 + (float(lo) + float(hi)) / 4:.2f} & {int(h.edges):,} & {f3(h.accuracy)} & {int(p.edges):,} & {f3(p.accuracy)} \\\\')
write('calibration', L)
T5 = pd.read_csv(f'{T}/T5_dataset_level.csv')
T5c = pd.read_csv(f'{T}/T5c_gain_vs_best_data_only.csv')
L = []
for fam in ['BNLearn', 'LLM-Graphs']:
    d = T5[T5.family == fam].copy()
    d['gain'] = d.arc - d['data']
    d = d.sort_values('gain', ascending=False)
    for i, (_, r) in enumerate(d.iterrows()):
        rec = (r.arc - r['data']) / (r.oracle - r['data']) if r.oracle - r['data'] > 1e-09 else float('nan')
        dv = r.arc - r.soft
        dvs = f'\\degrade{{{sg(dv)}}}' if dv < -0.02 else sg(dv)
        L.append((f'\\multirow{{{len(d)}}}{{*}}{{{fam}}}' if i == 0 else '') + f" & {nm(r.dataset)} & {f3(r.prior_edge_acc)} & {f3(r['data'])} & {f3(r.hard)} & {f3(r.soft)} & {f3(r.arc)} & {f3(r.oracle)} & {sg(r.gain)} & {dvs} & {f3(r.oracle - r.arc)} & {rec:.2f} \\\\")
    if fam == 'BNLearn':
        L.append('\\midrule')
write('dataset_effects', L)
piv = T5c.pivot_table(index=['family', 'dataset'], columns='method', values='delta_vs_best_data')
bd = T5c.drop_duplicates(['family', 'dataset']).set_index(['family', 'dataset']).best_data
piv['best_data'] = bd
piv = piv.sort_values('arc').head(6)
L = []
for (fam, ds), r in piv.iterrows():
    cells = [f'\\degrade{{{sg(r[k])}}}' if r[k] < 0 else sg(r[k]) for k in ['hard', 'soft', 'arc_orig', 'arc']]
    L.append(f'{fam} & {nm(ds)} & {f3(r.best_data)} & ' + ' & '.join(cells) + ' \\\\')
write('weak_cases', L)
NUM['weak_cases'] = piv.round(3).reset_index().to_dict('records')
T5b = pd.read_csv(f'{T}/T5c_gain_vs_best_data_only.csv')
NUM['neg_transfer_counts'] = {k: int((g.delta_vs_best_data < 0).sum()) for k, g in T5b.groupby('method')}
T6 = pd.read_csv(f'{T}/T6_sample_size.csv')
L = []
for fam in ['BNLearn', 'LLM-Graphs']:
    d = T6[T6.family == fam]
    for i, (_, r) in enumerate(d.iterrows()):
        L.append((f'\\multirow{{{len(d)}}}{{*}}{{{fam}}}' if i == 0 else '') + f" & {int(r.n):,} & {f3(r['data'])} & {f3(r.hard)} & {f3(r.soft)} & {f3(r.conflict)} & {f3(r.arc_orig)} & {f3(r.arc)} & {f3(r.oracle)} \\\\")
    if fam == 'BNLearn':
        L.append('\\midrule')
write('sample_size', L)
T2 = pd.read_csv(f'{T}/T2_structural_profile.csv')
lab2 = [('data', 'Data only'), ('hard', 'Hard'), ('soft', 'Soft'), ('conflict', 'Conflict-aware'), ('arc_orig', 'ARC-F'), ('arc', 'ARC'), ('oracle', 'OracleOrder'), ('random', 'RandomOrder'), ('wrong', 'WrongOrder')]
L = []
for fam in ['BNLearn', 'LLM-Graphs']:
    for i, (k, l) in enumerate(lab2):
        r = T2[(T2.family == fam) & (T2.method == k)].iloc[0]
        L.append((f'\\multirow{{{len(lab2)}}}{{*}}{{{fam}}}' if i == 0 else '') + f' & {l} & {f3(r.f1)} & {f3(r.precision)} & {f3(r.recall)} & {r.shd:.3f} & {f3(r.skeleton_f1)} & {f3(r.orient_f1)} & {r.reversed:.3f} & {r.n_undirected:.3f} \\\\')
    if fam == 'BNLearn':
        L.append('\\midrule')
write('structural', L)
L = []
for fam in ['BNLearn', 'LLM-Graphs']:
    for i, lr in enumerate(['PC', 'GES', 'HC-BIC']):
        q = m[(m.family == fam) & (m.learner == lr)].groupby('method').f1.mean()
        acc = m[(m.family == fam) & (m.learner == lr) & (m.method == 'arc')].prior_edge_acc.mean()
        L.append((f'\\multirow{{3}}{{*}}{{{fam}}}' if i == 0 else '') + f" & {lr} & {f3(q['data'])} & {f3(q['hard'])} & {f3(q['arc'])} & {f3(q['random'])} & {f3(q['wrong'])} & {f3(q['oracle'])} & {f3(acc)} \\\\")
    if fam == 'BNLearn':
        L.append('\\midrule')
write('order_controls', L)
idx = list(csv.DictReader(open(CODE / 'data/dataset_index.csv', encoding='utf-8-sig')))
rows = []

def eacc(nodes, true, order):
    return B.evaluate_order_prior(nodes, true, order)['llm_order_direct_edge_accuracy']
for ds in idx:
    c, d = (ds['collection'], ds['dataset'])
    dd = CODE / 'data' / ds['path']
    true = B.read_edges(dd / 'edges.csv')
    nodes = [r['node'] for r in B.load_node_metadata(dd)]
    row = {'collection': c, 'family': FAM[c], 'dataset': d, 'nodes': len(nodes), 'edges': len(true), 'listing_order': eacc(nodes, true, nodes)}
    old = json.load(open(Path('priors/submitted') / c / d / 'gpt-5.4-mini__full__order.json', encoding='utf-8'))
    row['original'] = eacc(nodes, true, old['ordered_nodes'])
    for mode in ['named_full', 'blind_full', 'blind_names', 'anon_full']:
        recs = P.load_orders(BL, c, d, 'gpt-5.4-mini', mode)
        a = [r['direct_edge_accuracy'] for r in recs]
        row[mode + '_mean'] = float(np.mean(a))
        row[mode + '_min'] = min(a)
        row[mode + '_first'] = a[0]
        if len(recs) > 1:
            row[mode + '_cons'] = eacc(nodes, true, P.consensus_prior(nodes, recs)['ordered_nodes'])
    pr = json.load(open(BL / c / d / 'gpt-5.4-mini__probe__perm0.json', encoding='utf-8'))
    row['recognized'] = pr['recognized']
    row['coverage'] = pr['recall_coverage']
    row['recalled'] = len(pr['recalled_edges'])
    row['probe_name'] = pr['benchmark_name']
    for mdl in ['deepseek-v4-flash', 'gemini-2.5-flash-lite']:
        recs = P.load_orders(BL, c, d, mdl, 'blind_full')
        row[mdl + '_k'] = len(recs)
        row[mdl + '_mean'] = float(np.mean([r['direct_edge_accuracy'] for r in recs])) if recs else np.nan
        row[mdl + '_cons'] = eacc(nodes, true, P.consensus_prior(nodes, recs)['ordered_nodes']) if recs else np.nan
    rows.append(row)
PB = pd.DataFrame(rows)
PB.to_csv(f'{T}/T16_prior_protocols_by_dataset.csv', index=False)
r_main = R[R.variant == 'main']
f1p = r_main.pivot_table(index='prior', columns='method', values='f1')
prot = [('original', 'gpt_original_prompt', 'Original prompt (dataset name, source listing order)', '1'), ('named_full_first', 'gpt_named_single', 'De-identified protocol plus dataset name', '1'), ('blind_full_first', 'gpt_blind_single', 'De-identified, one listing permutation', '1'), ('blind_full_cons', 'gpt_blind_consensus', 'De-identified, consensus of five permutations (primary)', '5'), ('blind_names_cons', 'gpt_names_consensus', 'Identifiers only, consensus', '5'), ('anon_full_cons', 'gpt_anon_consensus', 'Anonymised identifiers with descriptions, consensus', '5')]
L = []
for col, key, l, k in prot:
    L.append(f"{l} & {k} & {f3(PB[PB.family == 'BNLearn'][col].mean())} & {f3(PB[PB.family == 'LLM-Graphs'][col].mean())} & {f3(PB[col].mean())} & {f3(f1p.loc[key, 'hard_skeleton'])} & {f3(f1p.loc[key, 'soft'])} & {f3(f1p.loc[key, 'arc'])} \\\\")
write('prompt_protocols', L)
NUM['named_minus_blind_same_perm'] = {'mean': float((PB.named_full_first - PB.blind_full_first).mean()), 'lower': int((PB.named_full_first < PB.blind_full_first - 1e-09).sum()), 'higher': int((PB.named_full_first > PB.blind_full_first + 1e-09).sum()), 'equal': int(((PB.named_full_first - PB.blind_full_first).abs() < 1e-09).sum())}
NUM['listing_order_topological'] = PB[PB.listing_order > 0.999].dataset.tolist()
NUM['blind_min_single'] = PB.sort_values('blind_full_min')[['dataset', 'blind_full_min', 'blind_full_mean', 'blind_full_cons']].head(3).round(3).to_dict('records')
gain = T5.set_index('dataset').arc - T5.set_index('dataset')['data']
PB['arc_gain'] = PB.dataset.map(gain)
PB['arc_f1'] = PB.dataset.map(T5.set_index('dataset').arc)
strata = [('Self-reported recognition, recalls $\\geq 50\\%$ of true edges', PB[PB.recognized & (PB.coverage >= 0.5)]), ('Self-reported recognition, recalls $<50\\%$', PB[PB.recognized & (PB.coverage < 0.5)]), ('Not recognised', PB[~PB.recognized]), ('All graphs', PB)]
L = [f'{l} & {len(g)} & {f3(g.coverage.mean())} & {f3(g.original.mean())} & {f3(g.blind_full_cons.mean())} & {f3(g.anon_full_cons.mean())} & {f3(g.arc_f1.mean())} & {sg(g.arc_gain.mean())} \\\\' for l, g in strata]
write('probe_strata', L)
NUM['probe'] = {l: g.dataset.tolist() for l, g in strata[:3]}
L = []
for fam in ['BNLearn', 'LLM-Graphs']:
    d = PB[PB.family == fam]
    for i, (_, r) in enumerate(d.iterrows()):
        L.append((f'\\multirow{{{len(d)}}}{{*}}{{{fam}}}' if i == 0 else '') + f" & {nm(r.dataset)} & {f3(r.listing_order)} & {f3(r.original)} & {f3(r.blind_full_mean)} & {f3(r.blind_full_min)} & {f3(r.blind_full_cons)} & {f3(r.blind_names_cons)} & {f3(r.anon_full_cons)} & {('Yes' if r.recognized else 'No')} & {r.coverage:.2f} \\\\")
    if fam == 'BNLearn':
        L.append('\\midrule')
write('protocol_by_dataset', L)
L = []
for mdl, key, lab_, col in [('GPT-5.4-mini', 'gpt_blind_consensus', 5, 'blind_full_cons'), ('DeepSeek-V4-Flash', 'deepseek_blind_consensus', 3, 'deepseek-v4-flash_cons'), ('Gemini-2.5-Flash-Lite', 'gemini_blind_consensus', 3, 'gemini-2.5-flash-lite_cons')]:
    sub = r_main[r_main.prior == key]
    q = sub.pivot_table(index='family', columns='method', values='f1')
    allq = sub.groupby('method').f1.mean()
    L.append(f"{mdl} & {lab_} & {f3(PB[PB.family == 'BNLearn'][col].mean())} & {f3(PB[PB.family == 'LLM-Graphs'][col].mean())} & {f3(allq['hard_skeleton'])} & {f3(allq['soft'])} & {f3(allq['arc_selfconf'])} & {f3(allq['arc'])} \\\\")
write('providers', L)
NUM['gemini_calls'] = int(PB['gemini-2.5-flash-lite_k'].sum())
NUM['gemini_k_dist'] = PB['gemini-2.5-flash-lite_k'].value_counts().to_dict()
T8 = pd.read_csv(f'{T}/T8_equivalence_class.csv')
bic = pd.read_csv(f'{X}/bic_diag.csv')
L = []
dm = m[m.base_v.notna()]

def agg(meth):
    g = dm[dm.method == meth]
    return (g.base_reversed.sum() / g.base_directed.sum(), g.base_v_kept.sum() / g.base_v.sum(), g.in_base_class.mean(), g.f1.mean())
bl = {'hard_skeleton': 'hard_skeleton', 'soft': 'soft', 'arc': 'arc'}
for meth, l, bk in [('hard_skeleton', 'Hard (skeleton orientation)', 'hard_skeleton'), ('soft', 'Soft', 'soft'), ('arc_orig', 'ARC-F', None), ('arc', 'ARC', 'arc'), ('order_on_cpdag', 'Order on CPDAG', None), ('mec_consistent', 'Class-consistent', 'class_member')]:
    if meth == 'hard_skeleton':
        g = pd.concat([dm[(dm.method == 'hard') & (dm.base != 'hc_bic_lite')], dm[dm.method == 'hard_skeleton']])
        a = (g.base_reversed.sum() / g.base_directed.sum(), g.base_v_kept.sum() / g.base_v.sum(), g.in_base_class.mean(), g.f1.mean())
    else:
        a = agg(meth)
    if bk and bk != 'class_member':
        b = bic[bic.graph == bk]
        bs = f'{b.delta_vs_class_member.median():+.3f} & {(b.delta_vs_class_member >= -1e-09).mean():.3f}'
    elif bk == 'class_member':
        bs = '0 (reference) & --'
    else:
        bs = '-- & --'
    L.append(f'{l} & {a[0]:.3f} & {a[1]:.3f} & {a[2]:.3f} & {bs} \\\\')
L.append('\\midrule')
for bk, l in [('oracle_skeleton', 'True order on the same skeleton'), ('random_skeleton', 'Random order on the same skeleton')]:
    b = bic[bic.graph == bk]
    L.append(f'{l} & -- & -- & {b.in_base_class.mean():.3f} & {b.delta_vs_class_member.median():+.3f} & {(b.delta_vs_class_member >= -1e-09).mean():.3f} \\\\')
write('equivalence', L)
NUM['bic'] = {g: {'median': round(float(b.delta_vs_class_member.median()), 4), 'not_worse': round(float((b.delta_vs_class_member >= -1e-09).mean()), 3), 'in_class': round(float(b.in_base_class.mean()), 3), 'runs': len(b)} for g, b in bic.groupby('graph')}
NUM['bic_by_family'] = bic.assign(family=bic.collection.map(FAM)).groupby(['family', 'graph']).delta_vs_class_member.median().round(4).unstack().to_dict('index')
S = pd.read_csv(f'{X}/softprior.csv')
a3i = a3.assign(rho=a3.rho.astype(str))

def mainf(meth, lr=None):
    g = m[m.method == meth] if lr is None else m[(m.method == meth) & (m.learner == lr)]
    return g.f1.mean()
L = []
for meth, l in [('soft', 'Soft (fixed blend)'), ('order_on_cpdag', 'Order on CPDAG \\citep{vashishtha2025causalorder}'), ('mec_consistent', 'Class-consistent expert orientation \\citep{long2023imperfect}'), ('arc', 'ARC (this work)')]:
    c = lambda rho: f3(a3i[(a3i.method == meth) & (a3i.rho == rho)].f1.iloc[0])
    L.append(f"{l} & {f3(mainf(meth, 'PC'))} & {f3(mainf(meth, 'GES'))} & {f3(mainf(meth, 'HC-BIC'))} & {f3(mainf(meth))} & {c('0.5')} & {c('1.0')} & {c('rev')} \\\\")
key = ['dataset', 'n', 'seed']
s4 = S[S.method == 'hc_softprior_b4']
sp_main = s4[s4.prior == 'gpt_blind_consensus'].f1.mean()
spc = {r: s4[s4.prior == f'corrupt_{r}'].f1.mean() for r in ['0.5', '1.0', 'rev']}
hcC = C[(C.base == 'hc_bic_lite') & (C.rep == 0)].assign(rho=lambda d: d.rho.astype(str))
L.append('\\midrule')
for meth, l in [('soft', 'Soft, HC-BIC skeleton'), ('arc', 'ARC, HC-BIC skeleton')]:
    L.append(f"{l} & -- & -- & {f3(mainf(meth, 'HC-BIC'))} & -- & " + ' & '.join((f3(hcC[(hcC.method == meth) & (hcC.rho == r)].f1.mean()) for r in ['0.5', '1.0', 'rev'])) + ' \\\\')
L.append(f"Order prior as score penalty, HC-BIC \\citep{{ban2025harmonized}} & -- & -- & {f3(sp_main)} & -- & {f3(spc['0.5'])} & {f3(spc['1.0'])} & {f3(spc['rev'])} \\\\")
write('knowledge_guided', L)
NUM['softprior_runs'] = int(S.groupby(key).ngroups)
NUM['softprior_beta'] = S[S.prior == 'gpt_blind_consensus'].groupby('method').f1.mean().round(3).to_dict()
Lg = pd.read_csv(f'{X}/lingam.csv')
v = M[M.collection == 'llm_causal_order_graphs']
L = []
vn = [('main', 'Original: tanh, Gaussian noise'), ('tanh_laplace', 'tanh, Laplace noise'), ('lin_laplace', 'Linear, Laplace noise')]
rowsN = [('DirectLiNGAM', lambda var: Lg[(Lg.variant == var) & (Lg.method == 'direct_lingam')].f1.mean()), ('ICA-LiNGAM', lambda var: Lg[(Lg.variant == var) & (Lg.method == 'ica_lingam')].f1.mean())]
for meth, l in [('data', 'Data only (PC, GES, HC-BIC)'), ('hard', 'Hard'), ('soft', 'Soft'), ('arc', 'ARC'), ('oracle', 'OracleOrder')]:
    rowsN.append((l, lambda var, meth=meth: v[(v.variant == var) & (v.method == meth)].f1.mean()))
for i, (l, fn) in enumerate(rowsN):
    L.append(f'{l} & ' + ' & '.join((f3(fn(var)) for var, _ in vn)) + ' \\\\')
    if i == 1:
        L.append('\\midrule')
write('noise', L)
NUM['lingam_shd'] = Lg.groupby(['variant', 'method']).shd.mean().round(2).unstack().to_dict('index')
a = m[m.method == 'arc']
L = []
for fam in ['BNLearn', 'LLM-Graphs']:
    for i, lr in enumerate(['PC', 'GES', 'HC-BIC']):
        g = a[(a.family == fam) & (a.learner == lr)]
        pairs = g.n_directed.mean() + g.n_undirected.mean()
        L.append((f'\\multirow{{3}}{{*}}{{{fam}}}' if i == 0 else '') + f' & {lr} & {len(g)} & {g.prior_edge_acc.mean():.3f} & {g.rel_llm.mean():.3f} & {g.rel_pc.mean():.3f} & {g.conflicts.mean():.2f} & {g.llm_wins.sum() / max(g.conflicts.sum(), 1):.3f} & {g.abstain.mean():.2f} & {g.cycle_avoids.mean():.3f} \\\\')
    if fam == 'BNLearn':
        L.append('\\midrule')
write('gate_audit', L)
tt = collections.defaultdict(collections.Counter)
n = collections.Counter()
for f in glob.glob('runs/main/*.json'):
    r = json.load(open(f))
    k = FAM[r['collection']]
    n[k] += 1
    for kk, vv in r['time'].items():
        tt[k][kk] += vv
    if r['dataset'] == 'mildew':
        for kk, vv in r['time'].items():
            tt['of which Mildew'][kk] += vv
        n['of which Mildew'] += 1
L = []
for k in ['BNLearn', 'of which Mildew', 'LLM-Graphs']:
    t = tt[k]
    L.append(f"{k} & {n[k]} & {(t['pc_cl'] + t['ges_cl'] + t['hc_bic_lite']) / 60:.1f} & {t['boot_pc_cl'] / 60:.1f} & {t['boot_hc_bic_lite'] / 60:.1f} & {t['hc_order'] / 60:.1f} & {t['total'] / 60:.1f} \\\\")
tot = sum((tt[k] for k in ['BNLearn', 'LLM-Graphs']), collections.Counter())
L.append('\\midrule')
L.append(f"Total & {n['BNLearn'] + n['LLM-Graphs']} & {(tot['pc_cl'] + tot['ges_cl'] + tot['hc_bic_lite']) / 60:.1f} & {tot['boot_pc_cl'] / 60:.1f} & {tot['boot_hc_bic_lite'] / 60:.1f} & {tot['hc_order'] / 60:.1f} & {tot['total'] / 60:.1f} \\\\")
write('runtime', L)
NUM['runtime_total_min'] = round(tot['total'] / 60, 1)
ov = m.groupby('method')[['f1', 'shd', 'reversed', 'precision', 'recall', 'orient_f1', 'orient_acc', 'n_undirected']].mean()
NUM['overall'] = ov.loc[['data', 'hard', 'soft', 'conflict', 'arc_orig', 'arc', 'oracle', 'order_on_cpdag', 'mec_consistent']].round(3).to_dict('index')
NUM['T13'] = pd.read_csv(f'{T}/T13_reliability_estimates_summary.csv').round(3).to_dict('records')
G = pd.read_csv(f'{T}/T3b_gate_response_to_corruption.csv')
NUM['gate_response'] = G.round(3).to_dict('records')
aa = C[C.method == 'arc']
NUM['rel_spearman'] = round(float(aa[['rel_llm', 'prior_edge_acc']].corr(method='spearman').iloc[0, 1]), 3)
NUM['mec_in_class_soft_arc'] = {k: round(float(dm[dm.method == k].in_base_class.mean()), 3) for k in ['soft', 'arc', 'arc_orig', 'order_on_cpdag', 'mec_consistent']}
NUM['oracle_in_class'] = NUM['bic']['oracle_skeleton']['in_class']
NUM['skeleton'] = m[m.method == 'data'].groupby('family')[['skeleton_f1', 'missing_adj', 'extra_adj']].mean().round(3).to_dict('index')
NUM['oracle_gap_parts'] = {fam: {'oracle_f1': round(float(m[(m.family == fam) & (m.method == 'oracle')].f1.mean()), 3), 'oracle_recall': round(float(m[(m.family == fam) & (m.method == 'oracle')].recall.mean()), 3), 'oracle_precision': round(float(m[(m.family == fam) & (m.method == 'oracle')].precision.mean()), 3), 'skeleton_recall': None} for fam in ['BNLearn', 'LLM-Graphs']}
json.dump(NUM, open('output/tables/numbers_for_text.json', 'w'), indent=1, default=str, ensure_ascii=False)
print('tables:', sorted((p.name for p in O.glob('*.tex'))))
