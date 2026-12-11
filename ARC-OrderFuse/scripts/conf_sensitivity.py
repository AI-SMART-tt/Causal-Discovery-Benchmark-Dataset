import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = next((p for p in _Path(__file__).resolve().parents if (p / 'src').is_dir()))
_os.chdir(_ROOT)
_sys.path.insert(0, str(_ROOT / 'src'))
for _d in ('tables', 'figures', 'latex', 'tmp'):
    (_ROOT / 'output' / _d).mkdir(parents=True, exist_ok=True)
import sys, json, random, glob, multiprocessing as mp
from pathlib import Path
import pandas as pd
import evaluate_grid as E
import arcfuse as A
CONFS = [0.55, 0.65, 0.75, 0.9]

def proc(path):
    B = E.CFG['B']
    rec = json.loads(Path(path).read_text(encoding='utf-8'))
    if 'nodes' not in rec or rec['variant'] != 'main':
        return []
    nodes, coll, ds = (rec['nodes'], rec['collection'], rec['dataset'])
    true = {(a, b) for a, b in E.true_edges(coll, ds) if a in nodes and b in nodes}
    oracle = B.oracle_order_from_edges(nodes, true)
    rows = []
    for base in E.BASES:
        if base not in rec['base']:
            continue
        d0 = {tuple(e) for e in rec['base'][base]['directed']}
        u0 = {frozenset(e) for e in rec['base'][base]['undirected']}
        for rho in E.RHOS:
            for rep in range(1 if rho in (0.0, 'rev') else 2):
                rng = random.Random(B.stable_int('corrupt', ds, rec['n'], rec['seed'], rho, rep))
                order = E.corrupted_order(nodes, oracle, rho, rng)
                for c in CONFS:
                    pr = {'ordered_nodes': order, 'confidence': c, 'high_confidence_pairs': [], 'source': 'api', 'prompt_mode': 'full'}
                    out = E.legacy_rules(nodes, d0, u0, pr, base)
                    for name in ('soft', 'conflict'):
                        g = out[name][0]
                        rows.append(dict(collection=coll, dataset=ds, n=rec['n'], seed=rec['seed'], base=base, rho=str(rho), rep=rep, conf=c, method=name, f1=A.evaluate(nodes, true, g, set())['f1'], prior_edge_acc=E.order_edge_accuracy(order, true)))
    return rows
if __name__ == '__main__':
    runs, pri, code, out = sys.argv[1:5]
    files = sorted(glob.glob(f'{runs}/main/*.json'))
    rows = []
    with mp.Pool(4, initializer=E.init, initargs=(code, pri)) as pool:
        for r in pool.imap_unordered(proc, files, chunksize=4):
            rows += r
    D = pd.DataFrame(rows)
    D.to_csv(out, index=False)
    print(D.groupby(['rho', 'method', 'conf']).f1.mean().unstack().round(3))
