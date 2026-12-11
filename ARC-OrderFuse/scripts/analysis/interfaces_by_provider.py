import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = next((p for p in _Path(__file__).resolve().parents if (p / 'src').is_dir()))
_os.chdir(_ROOT)
_sys.path.insert(0, str(_ROOT / 'src'))
for _d in ('tables', 'figures', 'latex', 'tmp'):
    (_ROOT / 'output' / _d).mkdir(parents=True, exist_ok=True)
import sys, json, glob
import baseline as B, prior as P, arcfuse as A
from pathlib import Path
import multiprocessing as mp, pandas as pd
MODELS = {'deepseek_blind_consensus': 'deepseek-v4-flash', 'gemini_blind_consensus': 'gemini-2.5-flash-lite', 'gpt_blind_consensus': 'gpt-5.4-mini'}

def proc(f):
    r = json.load(open(f))
    nodes = r['nodes']
    coll, ds = (r['collection'], r['dataset'])
    true = {(a, b) for a, b in B.read_edges(Path('data') / coll / ds / 'edges.csv')}
    out = []
    for pn, model in MODELS.items():
        try:
            pr = P.consensus_prior(nodes, P.load_orders(Path('priors/blind'), coll, ds, model, 'blind_full'))
        except Exception as e:
            continue
        for base in ['pc_cl', 'ges_cl', 'hc_bic_lite']:
            d0 = {tuple(e) for e in r['base'][base]['directed']}
            u0 = {frozenset(e) for e in r['base'][base]['undirected']}
            cd, cu = A.dag_to_cpdag(nodes, d0) if base == 'hc_bic_lite' else (d0, u0)
            g1 = A.order_on_cpdag(nodes, cd, cu, pr['ordered_nodes'])
            g2 = A.mec_consistent_order(nodes, cd, cu, pr)
            out.append(dict(dataset=ds, n=r['n'], seed=r['seed'], base=base, prior=pn, method='order_on_cpdag', f1=A.evaluate(nodes, true, g1)['f1']))
            out.append(dict(dataset=ds, n=r['n'], seed=r['seed'], base=base, prior=pn, method='mec_consistent', f1=A.evaluate(nodes, true, g2[0], g2[1])['f1']))
    return out
if __name__ == '__main__':
    files = sorted(glob.glob('runs/main/*.json'))
    with mp.Pool(4) as p:
        rows = [x for o in p.imap_unordered(proc, files, chunksize=4) for x in o]
    D = pd.DataFrame(rows)
    D.to_csv('output/tables/T14e_interfaces_by_provider.csv', index=False)
    R = pd.read_csv(_os.path.join(_os.environ.get('ARC_RESULTS', 'results'), 'results_priors.csv'), low_memory=False)
    R = R[(R.variant == 'main') & R.prior.isin(MODELS)]
    a = R.groupby(['prior', 'method']).f1.mean().unstack()
    b = D.groupby(['prior', 'method']).f1.mean().unstack()
    print(pd.concat([a, b], axis=1).round(3))
