import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = next((p for p in _Path(__file__).resolve().parents if (p / 'src').is_dir()))
_os.chdir(_ROOT)
_sys.path.insert(0, str(_ROOT / 'src'))
for _d in ('tables', 'figures', 'latex', 'tmp'):
    (_ROOT / 'output' / _d).mkdir(parents=True, exist_ok=True)
import sys, json, glob, numpy as np, pandas as pd
import baseline as B, arcfuse as A, prior as P
from pathlib import Path
rows = []
for f in sorted(glob.glob('runs/main/*.json')):
    r = json.load(open(f))
    nodes = r['nodes']
    coll, ds = (r['collection'], r['dataset'])
    true = {(a, b) for a, b in B.read_edges(Path('data') / coll / ds / 'edges.csv')}
    prior = P.consensus_prior(nodes, P.load_orders(Path('priors/blind'), coll, ds, 'gpt-5.4-mini', 'blind_full'))
    for base in ['pc_cl', 'ges_cl', 'hc_bic_lite']:
        d0 = {tuple(e) for e in r['base'][base]['directed']}
        u0 = {frozenset(e) for e in r['base'][base]['undirected']}
        pairs = A.skeleton_pairs(d0, u0)
        votes = A.build_votes(pairs, prior, r['boot']['pc_cl'], r['boot']['hc_bic_lite'])
        a0 = {'llm': 0.8, 'pc': 0.75, 'hc': 0.75}
        a, _ = A.estimate_reliabilities(votes, a0)
        for p, v in votes.items():
            if p not in true and (p[1], p[0]) not in true:
                continue
            dL = sum((A.contribution(s, x, a) for s, x in v.items() if s != 'llm'))
            lv = v['llm']
            if dL * lv >= 0:
                continue
            L = dL + A.contribution('llm', lv, a)
            pr = A.sigmoid(L)
            res = 'abstain' if abs(pr - 0.5) < 0.05 else 'llm' if (L > 0) == (lv > 0) else 'data'
            data_right = (dL > 0) == (p in true)
            rows.append(dict(fam='BNLearn' if coll == 'bnlearn' else 'LLM-Graphs', n=r['n'], base=base, res=res, data_right=data_right, absHC=abs(v['hc'])))
D = pd.DataFrame(rows)
D.to_pickle('output/tmp/r22conf.pkl')
print(len(D))
print(D.groupby('res').data_right.agg(['size', 'mean']).round(3))
print(D.groupby(['fam', 'res']).data_right.agg(['size', 'mean']).round(3))
D['hcbin'] = pd.cut(D.absHC, [-0.01, 0.2, 0.6, 1.0])
print(D.groupby('hcbin').apply(lambda z: pd.Series(dict(n=len(z), data_right=z.data_right.mean(), data_win_share=(z.res == 'data').mean()))).round(3))
