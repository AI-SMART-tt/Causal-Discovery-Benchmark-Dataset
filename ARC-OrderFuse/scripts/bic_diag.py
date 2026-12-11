import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = next((p for p in _Path(__file__).resolve().parents if (p / 'src').is_dir()))
_os.chdir(_ROOT)
_sys.path.insert(0, str(_ROOT / 'src'))
for _d in ('tables', 'figures', 'latex', 'tmp'):
    (_ROOT / 'output' / _d).mkdir(parents=True, exist_ok=True)
import sys, json, glob, csv
from pathlib import Path
import baseline as B, arcfuse as A, prior as P, run_grid as G
G.CODE = Path('.')
PRI = Path('priors/blind')
args = B.build_arg_parser().parse_args([])
index = {r['dataset']: r for r in csv.DictReader(open(G.CODE / 'data/dataset_index.csv', encoding='utf-8-sig'))}
out = open(sys.argv[1], 'a', newline='')
w = None
done = set()
try:
    for r in csv.DictReader(open(sys.argv[1])):
        done.add((r['dataset'], r['n'], r['seed']))
except Exception:
    pass
sizes = [int(x) for x in sys.argv[2].split(',')]
files = sorted(glob.glob('runs/main/*.json'), key=lambda f: len(json.load(open(f))['nodes']))

def complete(nodes, directed, und, order):
    rank = {x: i for i, x in enumerate(order)}
    g = set(directed)
    for p in sorted(und, key=lambda q: tuple(sorted(q))):
        a, b = tuple(sorted(p))
        f, s = (a, b) if rank[a] < rank[b] else (b, a)
        if not A.has_path(g, s, f):
            g.add((f, s))
        elif not A.has_path(g, f, s):
            g.add((s, f))
    return g
for f in files:
    r = json.load(open(f))
    if r['n'] not in sizes or (r['dataset'], str(r['n']), str(r['seed'])) in done:
        continue
    ds = index[r['dataset']]
    nodes = r['nodes']
    h, rows, dt = G.load_data(ds, r['n'], r['seed'], 'main')
    sc = B.LocalBICScorer(h, rows, dt)

    def bic(g):
        pa = {x: set() for x in nodes}
        for a, b in g:
            pa[b].add(a)
        return sum((sc.score(x, pa[x]) for x in nodes)) / r['n']
    true = {(a, b) for a, b in B.read_edges(G.CODE / 'data' / ds['path'] / 'edges.csv')}
    prior = P.consensus_prior(nodes, P.load_orders(PRI, r['collection'], r['dataset'], 'gpt-5.4-mini', 'blind_full'))
    order = prior['ordered_nodes']
    oracle = B.oracle_order_from_edges(nodes, true)
    for base in ['pc_cl', 'ges_cl', 'hc_bic_lite']:
        d0 = {tuple(e) for e in r['base'][base]['directed']}
        u0 = {frozenset(e) for e in r['base'][base]['undirected']}
        cp = A.dag_to_cpdag(nodes, d0) if base == 'hc_bic_lite' else (d0, u0)
        ref = d0 if base == 'hc_bic_lite' else A.mec_consistent_order(nodes, cp[0], cp[1], prior)
        ref = complete(nodes, ref[0], ref[1], order) if isinstance(ref, tuple) else ref
        pred = {'directed_edges': d0, 'undirected_edges': u0, 'completed_edges': d0, 'extra': {}}
        lp = dict(prior, source='api', prompt_mode='full')
        graphs = {'class_member': ref, 'hard_skeleton': A.orient_by_order(d0, u0, order), 'soft': B.apply_soft_llm_prior_to_prediction(nodes, pred, order, base, lp, args, False)['directed_edges'], 'oracle_skeleton': A.orient_by_order(d0, u0, oracle), 'random_skeleton': A.orient_by_order(d0, u0, r['orders']['random'])}
        g, u, _ = A.arc_orient(nodes, d0, u0, prior, r['boot']['pc_cl'], r['boot']['hc_bic_lite'])
        graphs['arc'] = complete(nodes, g, u, order)
        try:
            ref_bic = bic(ref)
            for name, gr in graphs.items():
                md = A.mec_diagnostics(nodes, cp[0], cp[1], gr)
                row = {'collection': r['collection'], 'dataset': r['dataset'], 'n': r['n'], 'seed': r['seed'], 'base': base, 'graph': name, 'bic_per_sample': bic(gr), 'delta_vs_class_member': bic(gr) - ref_bic, 'in_base_class': md['in_base_class'], 'f1': A.evaluate(nodes, true, gr)['f1'], 'max_indegree': max([sum((1 for a, b in gr if b == x)) for x in nodes] or [0])}
                if w is None:
                    w = csv.DictWriter(out, fieldnames=list(row))
                    if out.tell() == 0:
                        w.writeheader()
                w.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()})
                out.flush()
        except Exception as exc:
            print('ERR', r['dataset'], r['n'], base, repr(exc)[:150], flush=True)
    print(r['dataset'], r['n'], r['seed'], flush=True)
