import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = next((p for p in _Path(__file__).resolve().parents if (p / 'src').is_dir()))
_os.chdir(_ROOT)
_sys.path.insert(0, str(_ROOT / 'src'))
for _d in ('tables', 'figures', 'latex', 'tmp'):
    (_ROOT / 'output' / _d).mkdir(parents=True, exist_ok=True)
import sys, numpy as np, pandas as pd
from scipy import stats
E, O = (sys.argv[1], sys.argv[2])
import os
os.makedirs(O, exist_ok=True)
M = pd.read_csv(f'{E}/results_main.csv', low_memory=False)
C = pd.read_csv(f'{E}/results_corruption.csv', low_memory=False)
R = pd.read_csv(f'{E}/results_priors.csv', low_memory=False)
FAM = {'bnlearn': 'BNLearn', 'llm_causal_order_graphs': 'LLM-Graphs'}
BASE = {'pc_cl': 'PC', 'ges_cl': 'GES', 'hc_bic_lite': 'HC-BIC'}
for d in (M, C, R):
    d['family'] = d.collection.map(FAM)
    d['learner'] = d.base.map(BASE)
m = M[M.variant == 'main'].copy()
CORE = ['data', 'hard', 'soft', 'conflict', 'arc_orig', 'arc', 'oracle']
rng = np.random.default_rng(12345)

def block_ci(df, value='f1', reps=2000):
    g = df.groupby('dataset')[value].agg(['sum', 'count'])
    s, c = (g['sum'].to_numpy(), g['count'].to_numpy())
    idx = rng.integers(0, len(s), size=(reps, len(s)))
    b = s[idx].sum(1) / c[idx].sum(1)
    return (s.sum() / c.sum(), np.percentile(b, 2.5), np.percentile(b, 97.5))
rows = []
for fam in FAM.values():
    for lr in BASE.values():
        for meth in CORE:
            d = m[(m.family == fam) & (m.learner == lr) & (m.method == meth)]
            mu, lo, hi = block_ci(d)
            rows.append({'family': fam, 'learner': lr, 'method': meth, 'f1': mu, 'ci_lo': lo, 'ci_hi': hi, 'shd': d.shd.mean(), 'runs': len(d)})
T1 = pd.DataFrame(rows)
T1.to_csv(f'{O}/T1_main_f1_ci.csv', index=False)
prof = ['data', 'hard', 'soft', 'conflict', 'arc_orig', 'arc', 'order_on_cpdag', 'mec_consistent', 'oracle', 'random', 'wrong']
T2 = m[m.method.isin(prof)].groupby(['family', 'method'])[['f1', 'precision', 'recall', 'shd', 'skeleton_f1', 'orient_f1', 'orient_acc', 'reversed', 'n_undirected']].mean().reset_index()
T2['method'] = pd.Categorical(T2.method, prof)
T2.sort_values(['family', 'method']).to_csv(f'{O}/T2_structural_profile.csv', index=False)
cm = ['data', 'hard_skeleton', 'soft', 'conflict', 'arc_orig', 'arc', 'arc_fixed_eta', 'arc_no_update', 'arc_hc_only', 'arc_pc_only', 'arc_estimate_all', 'arc_unsigned', 'order_on_cpdag', 'mec_consistent']
key = ['dataset', 'n', 'seed', 'base', 'rho', 'rep']
dref = C[C.method == 'data'].set_index(key).f1
rows = []
C['size'] = np.where(C.dataset.map(M.drop_duplicates('dataset').set_index('dataset').collection).notna() & C.dataset.isin(m[m.method == 'data'].groupby('dataset').n_directed.mean().index), '', '')
nodes = {'asia': 8, 'cancer': 5, 'earthquake': 5, 'survey': 6, 'sachs': 11, 'child': 20, 'insurance': 27, 'alarm': 37, 'mildew': 35, 'cancer_paper_repo': 5, 'asia_paper_repo': 8, 'child_paper_repo': 20, 'earthquake_paper_repo': 5, 'survey_paper_repo': 6, 'insurance_paper_repo': 27, 'covid_paper_repo': 11, 'alzheimers_paper_repo': 11, 'neuropathic_paper_repo': 24, 'asia_m': 7, 'neuropathic_observable_c6c7': 26}
C['graph_size'] = C.dataset.map(lambda x: 'large (>=20 nodes)' if nodes[x] >= 20 else 'small (<20 nodes)')
for scope, sub in [('all', C), ('BNLearn', C[C.family == 'BNLearn']), ('LLM-Graphs', C[C.family == 'LLM-Graphs']), ('large (>=20 nodes)', C[C.graph_size.str.startswith('large')]), ('small (<20 nodes)', C[C.graph_size.str.startswith('small')])]:
    for rho, g in sub.groupby('rho'):
        acc = g.prior_edge_acc.mean()
        for meth in cm:
            d = g[g.method == meth]
            if d.empty:
                continue
            mu, lo, hi = block_ci(d)
            neg = (d.set_index(key).f1 < dref.reindex(d.set_index(key).index) - 1e-09).mean()
            rows.append({'scope': scope, 'rho': rho, 'prior_edge_acc': acc, 'method': meth, 'f1': mu, 'ci_lo': lo, 'ci_hi': hi, 'reversed': d.reversed.mean(), 'below_data_only_rate': neg})
T3 = pd.DataFrame(rows)
T3.to_csv(f'{O}/T3_corruption_sweep.csv', index=False)
abl = [x for x in m.method.unique() if x.startswith('arc')]
T4 = m[m.method.isin(abl)].pivot_table(index='method', columns='family', values='f1')
T4['All'] = m[m.method.isin(abl)].groupby('method').f1.mean()
T4['SHD'] = m[m.method.isin(abl)].groupby('method').shd.mean()
T4.reset_index().to_csv(f'{O}/T4_ablation_sensitivity.csv', index=False)
T5 = m[m.method.isin(CORE + ['order_on_cpdag', 'mec_consistent'])].pivot_table(index=['family', 'dataset'], columns='method', values='f1')
T5['prior_edge_acc'] = m[m.method == 'arc'].groupby(['family', 'dataset']).prior_edge_acc.mean()
T5.reset_index().to_csv(f'{O}/T5_dataset_level.csv', index=False)
T5b = m[m.method.isin(['data', 'hard', 'soft', 'arc_orig', 'arc', 'oracle'])].pivot_table(index=['family', 'dataset', 'learner'], columns='method', values='f1').reset_index()
T5b.to_csv(f'{O}/T5b_dataset_by_learner.csv', index=False)
best_data = T5b.groupby(['family', 'dataset'])['data'].max()
nt = []
for meth in ['hard', 'soft', 'arc_orig', 'arc']:
    bm = T5b.groupby(['family', 'dataset'])[meth].max()
    same = T5b.set_index(['family', 'dataset', 'learner'])
    nt.append(pd.DataFrame({'method': meth, 'best_guided': bm, 'best_data': best_data, 'delta_vs_best_data': bm - best_data}).reset_index())
pd.concat(nt).to_csv(f'{O}/T5c_gain_vs_best_data_only.csv', index=False)
m[m.method.isin(CORE)].pivot_table(index=['family', 'n'], columns='method', values='f1')[CORE].reset_index().to_csv(f'{O}/T6_sample_size.csv', index=False)
T7 = R[R.variant == 'main'].pivot_table(index='prior', columns='method', values='f1')
T7['prior_edge_acc'] = R[R.variant == 'main'].groupby('prior').prior_edge_acc.mean()
T7f = R[R.variant == 'main'].pivot_table(index=['prior', 'family'], columns='method', values='f1').reset_index()
T7.reset_index().to_csv(f'{O}/T7_prior_sources.csv', index=False)
T7f.to_csv(f'{O}/T7b_prior_sources_by_family.csv', index=False)
dm = m[m.method.isin(['hard', 'hard_skeleton', 'soft', 'conflict', 'arc_orig', 'arc', 'order_on_cpdag', 'mec_consistent']) & m.base_v.notna()]
g = dm.groupby(['learner', 'method'])[['base_directed', 'base_reversed', 'base_v', 'base_v_kept', 'new_v']].sum()
g['reversed_base_edge_share'] = g.base_reversed / g.base_directed
g['base_v_kept_share'] = g.base_v_kept / g.base_v.replace(0, np.nan)
g['in_base_class_rate'] = dm.groupby(['learner', 'method']).in_base_class.mean()
g['f1'] = dm.groupby(['learner', 'method']).f1.mean()
g.reset_index().to_csv(f'{O}/T8_equivalence_class.csv', index=False)
rows = []
for lr in list(BASE.values()) + ['all']:
    sub = m if lr == 'all' else m[m.learner == lr]
    piv_ds = sub[sub.method.isin(CORE)].pivot_table(index='dataset', columns='method', values='f1')
    piv_run = sub[sub.method.isin(CORE)].pivot_table(index=['dataset', 'n', 'seed', 'base'], columns='method', values='f1')
    for a, b in [('arc', 'data'), ('arc', 'soft'), ('arc', 'hard'), ('arc', 'conflict'), ('arc', 'arc_orig'), ('soft', 'data'), ('oracle', 'arc')]:
        d = piv_ds[a] - piv_ds[b]
        dr = piv_run[a] - piv_run[b]
        bs = rng.choice(d.to_numpy(), size=(4000, len(d))).mean(1)
        try:
            w = stats.wilcoxon(d).pvalue
        except ValueError:
            w = 1.0
        rows.append({'learner': lr, 'contrast': f'{a} - {b}', 'delta_f1_dataset_mean': d.mean(), 'ci_lo': np.percentile(bs, 2.5), 'ci_hi': np.percentile(bs, 97.5), 'wilcoxon_p_datasets': w, 'datasets_better': int((d > 1e-09).sum()), 'datasets_worse': int((d < -1e-09).sum()), 'delta_f1_run_mean': dr.mean(), 'runs_better': int((dr > 1e-09).sum()), 'runs_worse': int((dr < -1e-09).sum()), 'runs_equal': int((dr.abs() <= 1e-09).sum())})
pd.DataFrame(rows).to_csv(f'{O}/T9_paired_tests.csv', index=False)
v = M[M.collection == 'llm_causal_order_graphs']
v[v.method.isin(CORE + ['order_on_cpdag', 'mec_consistent'])].pivot_table(index=['variant', 'learner'], columns='method', values='f1').reset_index().to_csv(f'{O}/T10_sem_variants.csv', index=False)
a = m[m.method == 'arc']
a.groupby(['family', 'learner'])[['rel_llm', 'rel_pc', 'prior_edge_acc', 'conflicts', 'llm_wins', 'data_wins', 'abstain', 'cycle_avoids', 'n_directed']].mean().reset_index().to_csv(f'{O}/T11_gate_audit.csv', index=False)
a.groupby(['family', 'dataset'])[['rel_llm', 'rel_pc', 'prior_edge_acc', 'conflicts', 'llm_wins', 'data_wins', 'abstain']].mean().reset_index().to_csv(f'{O}/T11b_gate_audit_by_dataset.csv', index=False)
print('tables written to', O)
pd.set_option('display.width', 220)
print(T1.pivot_table(index=['family', 'learner'], columns='method', values='f1')[CORE].round(3))
print(pd.read_csv(f'{O}/T9_paired_tests.csv').query("learner=='all'").round(4).to_string())
print(pd.read_csv(f'{O}/T5c_gain_vs_best_data_only.csv').query('delta_vs_best_data < 0.02').round(3).to_string())
t = T3[T3.scope.isin(['large (>=20 nodes)', 'small (<20 nodes)'])].pivot_table(index=['scope', 'rho'], columns='method', values='f1')[['data', 'soft', 'arc_orig', 'arc', 'order_on_cpdag', 'mec_consistent']]
print(t.round(3))
print(T3[T3.scope == 'all'].pivot_table(index='rho', columns='method', values='below_data_only_rate')[['soft', 'arc_orig', 'arc', 'order_on_cpdag', 'mec_consistent']].round(3))
