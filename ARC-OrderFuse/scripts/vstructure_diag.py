import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = next((p for p in _Path(__file__).resolve().parents if (p / 'src').is_dir()))
_os.chdir(_ROOT)
_sys.path.insert(0, str(_ROOT / 'src'))
for _d in ('tables', 'figures', 'latex', 'tmp'):
    (_ROOT / 'output' / _d).mkdir(parents=True, exist_ok=True)
import sys, json, glob, collections
import baseline as B, prior as P, arcfuse as A
from pathlib import Path
import multiprocessing as mp, pandas as pd

def vs(directed, adj):
    return A.v_structures(directed, adj)

def proc(f):
    r = json.load(open(f))
    nodes = r['nodes']
    coll, ds = (r['collection'], r['dataset'])
    true = {(a, b) for a, b in B.read_edges(Path('data') / coll / ds / 'edges.csv')}
    tadj = {frozenset(e) for e in true}
    tv = A.v_structures(true, tadj)
    pr = P.consensus_prior(nodes, P.load_orders(Path('priors/blind'), coll, ds, 'gpt-5.4-mini', 'blind_full'))
    oracle = B.oracle_order_from_edges(nodes, true)
    out = []
    for base in ['pc_cl', 'ges_cl', 'hc_bic_lite']:
        d0 = {tuple(e) for e in r['base'][base]['directed']}
        u0 = {frozenset(e) for e in r['base'][base]['undirected']}
        cd, cu = A.dag_to_cpdag(nodes, d0) if base == 'hc_bic_lite' else (d0, u0)
        adj = {frozenset(e) for e in cd} | set(cu)
        bv = A.v_structures(cd, adj)
        g, u, _ = A.arc_orient(nodes, d0, u0, pr, r['boot']['pc_cl'], r['boot']['hc_bic_lite'])
        ov = A.v_structures(g, adj)
        hard = A.orient_by_order(d0, u0, pr['ordered_nodes'])
        hv = A.v_structures(hard, adj)
        orc = A.orient_by_order(d0, u0, oracle)
        orv = A.v_structures(orc, adj)
        for name, v in [('arc', ov), ('hard', hv), ('oracle', orv)]:
            kept = bv & v
            removed = bv - v
            new = v - bv
            out.append(dict(dataset=ds, coll=coll, n=r['n'], seed=r['seed'], base=base, graph=name, base_v=len(bv), base_v_true=len(bv & tv), kept=len(kept), kept_true=len(kept & tv), removed=len(removed), removed_true=len(removed & tv), new=len(new), new_true=len(new & tv), out_v=len(v), out_v_true=len(v & tv), in_class=int(A.mec_diagnostics(nodes, cd, cu, g if name == 'arc' else hard if name == 'hard' else orc)['in_base_class'])))
    return out
if __name__ == '__main__':
    files = sorted(glob.glob('runs/main/*.json'))
    with mp.Pool(4) as p:
        rows = [x for o in p.imap_unordered(proc, files, chunksize=4) for x in o]
    D = pd.DataFrame(rows)
    D.to_csv('output/tables/T8c_vstructure_correctness.csv', index=False)
    g = D.groupby(['base', 'graph'])[['base_v', 'base_v_true', 'kept', 'kept_true', 'removed', 'removed_true', 'new', 'new_true', 'out_v', 'out_v_true', 'in_class']].sum()
    g['in_class'] = D.groupby(['base', 'graph']).in_class.mean()
    g['base_prec'] = g.base_v_true / g.base_v
    g['kept_prec'] = g.kept_true / g.kept
    g['removed_prec'] = g.removed_true / g.removed
    g['new_prec'] = g.new_true / g.new
    g['out_prec'] = g.out_v_true / g.out_v
    pd.set_option('display.width', 250)
    print(g.round(3).to_string())
