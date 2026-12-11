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
PRI = Path('priors/blind')
bins = collections.defaultdict(lambda: [0, 0])
for var in ['main', 'tanh_laplace', 'lin_laplace']:
    for f in sorted(glob.glob(f'runs/{var}/*.json')):
        r = json.load(open(f))
        if r['collection'] == 'bnlearn':
            continue
        nodes = r['nodes']
        coll, ds = (r['collection'], r['dataset'])
        true = {(a, b) for a, b in B.read_edges(Path('data') / coll / ds / 'edges.csv')}
        prior = P.consensus_prior(nodes, P.load_orders(PRI, coll, ds, 'gpt-5.4-mini', 'blind_full'))
        d0 = {tuple(e) for e in r['base']['pc_cl']['directed']}
        u0 = {frozenset(e) for e in r['base']['pc_cl']['undirected']}
        votes = A.build_votes(A.skeleton_pairs(d0, u0), prior, r['boot']['pc_cl'], r['boot']['hc_bic_lite'])
        for (a, b), v in votes.items():
            x = v['hc']
            if x == 0 or ((a, b) not in true and (b, a) not in true):
                continue
            ok = (x > 0) == ((a, b) in true)
            k = min(int(abs(x) * 5), 4)
            bins[var, k][0] += 1
            bins[var, k][1] += ok
rows = [{'variant': v, 'bin': f'{k / 5:.1f}-{(k + 1) / 5:.1f}', 'edges': n, 'acc': c / n} for (v, k), (n, c) in sorted(bins.items())]
D = pd.DataFrame(rows)
print(D.pivot_table(index='variant', columns='bin', values='acc').round(3))
D.to_csv('output/tables/T12e_hc_vote_calibration_by_sem.csv', index=False)
