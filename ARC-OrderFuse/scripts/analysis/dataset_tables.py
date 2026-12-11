import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = next((p for p in _Path(__file__).resolve().parents if (p / 'src').is_dir()))
_os.chdir(_ROOT)
_sys.path.insert(0, str(_ROOT / 'src'))
for _d in ('tables', 'figures', 'latex', 'tmp'):
    (_ROOT / 'output' / _d).mkdir(parents=True, exist_ok=True)
import pandas as pd, numpy as np, json
M = pd.read_csv(_os.path.join(_os.environ.get('ARC_RESULTS', 'results'), 'results_main.csv'), low_memory=False)
M = M[M.variant == 'main']
NAME = {'asia': 'Asia', 'cancer': 'Cancer', 'earthquake': 'Earthquake', 'survey': 'Survey', 'sachs': 'Sachs', 'child': 'Child', 'insurance': 'Insurance', 'alarm': 'Alarm', 'mildew': 'Mildew', 'asia_m': 'Asia-M', 'covid_paper_repo': 'COVID', 'asia_paper_repo': 'Asia', 'alzheimers_paper_repo': "Alzheimer's", 'insurance_paper_repo': 'Insurance', 'survey_paper_repo': 'Survey', 'cancer_paper_repo': 'Cancer', 'earthquake_paper_repo': 'Earthquake', 'neuropathic_paper_repo': 'Neuropathic', 'child_paper_repo': 'Child', 'neuropathic_observable_c6c7': 'Neuropathic C6--C7'}
LN = {'pc_cl': 'PC', 'ges_cl': 'GES', 'hc_bic_lite': 'HC-BIC'}
M['family'] = np.where(M.collection == 'bnlearn', 'BNLearn', 'LLM-Graphs')
cols = ['f1', 'shd', 'precision', 'recall', 'orient_f1', 'skeleton_f1', 'missing_adj', 'extra_adj', 'reversed']
G = M.groupby(['family', 'dataset', 'method', 'base'])[cols].mean().reset_index()
acc = M[M.method == 'arc'].groupby('dataset').prior_edge_acc.mean()
rows = []
for (fam, ds), z in G.groupby(['family', 'dataset']):
    r = dict(family=fam, dataset=ds, name=NAME[ds], acc=acc[ds])
    for m in ['data', 'hard', 'soft', 'conflict', 'arc', 'oracle']:
        q = z[z.method == m].sort_values('f1', ascending=False).iloc[0]
        r[m] = q.f1
        r[m + '_base'] = LN[q.base]
        if m == 'arc':
            for c in cols:
                r['arc_' + c] = q[c]
        if m == 'data':
            for c in cols:
                r['data_' + c] = q[c]
    p = z.pivot(index='base', columns='method', values='f1')
    r['arc_below_matched'] = int((p.arc < p.data - 1e-09).sum())
    r['soft_below_matched'] = int((p.soft < p.data - 1e-09).sum())
    r['hard_below_matched'] = int((p.hard < p.data - 1e-09).sum())
    rows.append(r)
D = pd.DataFrame(rows)
for m in ['hard', 'soft', 'arc']:
    D['d_' + m] = D[m] - D.data
D['recovery'] = (D.arc - D.data) / (D.oracle - D.data)
D['gap'] = D.oracle - D.arc
D = D.sort_values(['family', 'd_arc'], ascending=[True, False])
D.to_csv('output/tables/T5d_dataset_level_fixed_rules.csv', index=False)
pd.set_option('display.width', 250)
print(D[['family', 'name', 'acc', 'data', 'data_base', 'hard', 'soft', 'arc', 'arc_base', 'oracle', 'd_hard', 'd_soft', 'd_arc', 'recovery', 'arc_below_matched', 'soft_below_matched', 'hard_below_matched']].round(3).to_string())
print('mean d_arc', D.d_arc.mean(), 'mean d_soft', D.d_soft.mean(), 'neg soft', (D.d_soft < 0).sum(), 'neg hard', (D.d_hard < 0).sum(), 'neg arc', (D.d_arc < 0).sum())
