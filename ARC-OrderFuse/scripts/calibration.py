import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = next((p for p in _Path(__file__).resolve().parents if (p / 'src').is_dir()))
_os.chdir(_ROOT)
_sys.path.insert(0, str(_ROOT / 'src'))
for _d in ('tables', 'figures', 'latex', 'tmp'):
    (_ROOT / 'output' / _d).mkdir(parents=True, exist_ok=True)
import sys, json, glob, csv, collections, numpy as np, pandas as pd
import baseline as B, arcfuse as A, prior as P
from pathlib import Path
RUNS, PRI, OUT = (sys.argv[1], Path(sys.argv[2]), sys.argv[3])
bins = collections.defaultdict(lambda: [0, 0])
rel = []
for f in sorted(glob.glob(f'{RUNS}/main/*.json')):
    r = json.load(open(f))
    nodes = r['nodes']
    coll, ds = (r['collection'], r['dataset'])
    true = {(a, b) for a, b in B.read_edges(Path('data') / coll / ds / 'edges.csv')}
    prior = P.consensus_prior(nodes, P.load_orders(PRI, coll, ds, 'gpt-5.4-mini', 'blind_full'))
    size = 'large' if len(nodes) >= 20 else 'small'
    for base in ['pc_cl', 'ges_cl', 'hc_bic_lite']:
        d0 = {tuple(e) for e in r['base'][base]['directed']}
        u0 = {frozenset(e) for e in r['base'][base]['undirected']}
        pairs = A.skeleton_pairs(d0, u0)
        votes = A.build_votes(pairs, prior, r['boot']['pc_cl'], r['boot']['hc_bic_lite'])
        _, _, audit = A.arc_orient(nodes, d0, u0, prior, r['boot']['pc_cl'], r['boot']['hc_bic_lite'])
        acc = {}
        for s in ['pc', 'hc', 'llm']:
            num = den = 0.0
            for (a, b), v in votes.items():
                x = v[s]
                if x == 0 or ((a, b) not in true and (b, a) not in true):
                    continue
                ok = (x > 0) == ((a, b) in true)
                num += abs(x) * ok
                den += abs(x)
                if s != 'llm' and base == 'pc_cl':
                    k = min(int(abs(x) * 5), 4)
                    bins[s, size, k][0] += 1
                    bins[s, size, k][1] += ok
                    bins[s, 'all', k][0] += 1
                    bins[s, 'all', k][1] += ok
            acc[s] = num / den if den > 0 else np.nan
        rel.append({'collection': coll, 'dataset': ds, 'n': r['n'], 'seed': r['seed'], 'base': base, 'size': size, **{f'est_{s}': audit.get(f'rel_{s}', np.nan) for s in acc}, **{f'true_{s}': acc[s] for s in acc}, **{f'neff_{s}': audit.get(f'neff_{s}', np.nan) for s in acc}})
rows = [{'source': s, 'graph_size': z, 'stability_bin': f'{k / 5:.1f}-{(k + 1) / 5:.1f}', 'edges': v[0], 'accuracy': v[1] / v[0]} for (s, z, k), v in sorted(bins.items())]
pd.DataFrame(rows).to_csv(f'{OUT}/T12_vote_calibration.csv', index=False)
R = pd.DataFrame(rel)
R.to_csv(f'{OUT}/T13_reliability_estimates_runs.csv', index=False)
summ = []
for s in ['llm', 'pc']:
    d = R.dropna(subset=[f'true_{s}'])
    summ.append({'source': s, 'runs': len(d), 'mean_estimated': d[f'est_{s}'].mean(), 'mean_actual': d[f'true_{s}'].mean(), 'mean_abs_error': (d[f'est_{s}'] - d[f'true_{s}']).abs().mean(), 'spearman': d[[f'est_{s}', f'true_{s}']].corr(method='spearman').iloc[0, 1]})
pd.DataFrame(summ).to_csv(f'{OUT}/T13_reliability_estimates_summary.csv', index=False)
pd.set_option('display.width', 200)
print(pd.DataFrame(rows).pivot_table(index=['source', 'graph_size'], columns='stability_bin', values='accuracy').round(3))
print(pd.DataFrame(rows).pivot_table(index=['source', 'graph_size'], columns='stability_bin', values='edges'))
print(pd.DataFrame(summ).round(3))
print(R.groupby('dataset')[['est_llm', 'true_llm', 'est_pc', 'true_pc', 'true_hc']].mean().round(2))
