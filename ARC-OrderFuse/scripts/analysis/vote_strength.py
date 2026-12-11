import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = next((p for p in _Path(__file__).resolve().parents if (p / 'src').is_dir()))
_os.chdir(_ROOT)
_sys.path.insert(0, str(_ROOT / 'src'))
for _d in ('tables', 'figures', 'latex', 'tmp'):
    (_ROOT / 'output' / _d).mkdir(parents=True, exist_ok=True)
import sys, json, glob, collections, numpy as np, pandas as pd
import baseline as B, arcfuse as A, prior as P
from pathlib import Path
PRI = Path(sys.argv[1])
rows = []
for f in sorted(glob.glob('runs/main/*.json')):
    r = json.load(open(f))
    nodes = r['nodes']
    coll, ds = (r['collection'], r['dataset'])
    true = {(a, b) for a, b in B.read_edges(Path('data') / coll / ds / 'edges.csv')}
    prior = P.consensus_prior(nodes, P.load_orders(PRI, coll, ds, 'gpt-5.4-mini', 'blind_full'))
    base = 'pc_cl'
    d0 = {tuple(e) for e in r['base'][base]['directed']}
    u0 = {frozenset(e) for e in r['base'][base]['undirected']}
    pairs = A.skeleton_pairs(d0, u0)
    votes = A.build_votes(pairs, prior, r['boot']['pc_cl'], r['boot']['hc_bic_lite'])
    sd = []
    for (a, b), v in votes.items():
        istrue = (a, b) in true or (b, a) in true
        for s in ['pc', 'hc']:
            x = v[s]
            rows.append(dict(fam='BNLearn' if coll == 'bnlearn' else 'LLM-Graphs', ds=ds, n=r['n'], seed=r['seed'], src=s, absx=abs(x), true_adj=istrue, ok=(x > 0) == ((a, b) in true) if x != 0 and istrue else np.nan, dirbase=(a, b) in d0 or (b, a) in d0))
D = pd.DataFrame(rows)
D.to_pickle('output/tmp/r22.pkl')
for s in ['hc', 'pc']:
    d = D[D.src == s]
    g = d.groupby('n').agg(edges=('absx', 'size'), mean_abs=('absx', 'mean'), sd_abs=('absx', 'std'), strong=('absx', lambda z: (z >= 0.6).mean()), acc=('ok', 'mean'))
    print(s)
    print(g.round(3))
    w = d[d.dirbase].groupby(['ds', 'n', 'seed']).absx.std()
    print('within-run sd among directed base edges: mean', round(w.mean(), 3), 'share runs sd>0', round((w > 0).mean(), 3))
