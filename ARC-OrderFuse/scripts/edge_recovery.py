import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = next((p for p in _Path(__file__).resolve().parents if (p / 'src').is_dir()))
_os.chdir(_ROOT)
_sys.path.insert(0, str(_ROOT / 'src'))
for _d in ('tables', 'figures', 'latex', 'tmp'):
    (_ROOT / 'output' / _d).mkdir(parents=True, exist_ok=True)
import sys, csv, json, glob, random, collections
from pathlib import Path
import baseline as B, arcfuse as A, prior as P, run_grid as G
G.CODE = Path('.')
PRI = Path('priors/blind')
index = {r['dataset']: r for r in csv.DictReader(open(G.CODE / 'data/dataset_index.csv', encoding='utf-8-sig'))}
outp = Path(sys.argv[1])
done = set()
if outp.exists():
    for r in csv.DictReader(open(outp)):
        done.add((r['dataset'], r['n'], r['seed']))
fh = open(outp, 'a', newline='')
w = None

def proposals(nodes, recs):
    cnt = collections.Counter()
    for rec in recs:
        seen = set()
        for p in rec.get('high_confidence_pairs', []) or []:
            a, b = (p.get('before'), p.get('after'))
            if a in nodes and b in nodes and (a != b) and ((a, b) not in seen):
                seen.add((a, b))
                cnt[a, b] += 1
    K = len(recs)
    return [(ab, c) for ab, c in cnt.most_common() if c > K / 2 and cnt.get((ab[1], ab[0]), 0) == 0]

def verify(nodes, g, adj, cands, sc, max_parents=3):
    g = set(g)
    adj = set(adj)
    pa = {x: {a for a, b in g if b == x} for x in nodes}
    acc = []
    for a, b in cands:
        if frozenset((a, b)) in adj or len(pa[b]) >= max_parents or A.has_path(g, b, a):
            continue
        if sc.score(b, pa[b] | {a}) > sc.score(b, pa[b]) + 1e-09:
            g.add((a, b))
            adj.add(frozenset((a, b)))
            pa[b].add(a)
            acc.append((a, b))
    return (g, acc)
files = sorted(glob.glob('runs/main/*.json'), key=lambda f: (len(json.load(open(f))['nodes']), f))
for f in files:
    r = json.load(open(f))
    if (r['dataset'], str(r['n']), str(r['seed'])) in done:
        continue
    ds = index[r['dataset']]
    nodes = r['nodes']
    true = {(a, b) for a, b in B.read_edges(G.CODE / 'data' / ds['path'] / 'edges.csv')}
    tskel = {frozenset(e) for e in true}
    recs = P.load_orders(PRI, r['collection'], r['dataset'], 'gpt-5.4-mini', 'blind_full')
    prior = P.consensus_prior(nodes, recs)
    rank = {x: i for i, x in enumerate(prior['ordered_nodes'])}
    props = proposals(nodes, recs)
    h, rows, dt = G.load_data(ds, r['n'], r['seed'], 'main')
    sc = B.LocalBICScorer(h, rows, dt)
    for base in ['pc_cl', 'ges_cl', 'hc_bic_lite']:
        d0 = {tuple(e) for e in r['base'][base]['directed']}
        u0 = {frozenset(e) for e in r['base'][base]['undirected']}
        g, u, _ = A.arc_orient(nodes, d0, u0, prior, r['boot']['pc_cl'], r['boot']['hc_bic_lite'])
        adj = {frozenset(e) for e in g} | set(u)
        e0 = A.evaluate(nodes, true, g, u)
        cands = [ab for ab, c in props if frozenset(ab) not in adj]
        g1, acc = verify(nodes, g, adj, cands, sc)
        e1 = A.evaluate(nodes, true, g1, u)
        g_all = set(g) | {ab for ab in cands if not A.has_path(g, ab[1], ab[0])}
        e_all = A.evaluate(nodes, true, g_all, u)
        rng = random.Random(B.stable_int('edge_ctrl', r['dataset'], r['n'], r['seed'], base))
        pool = [(a, b) for a in nodes for b in nodes if rank[a] < rank[b] and frozenset((a, b)) not in adj]
        rng.shuffle(pool)
        g2, acc2 = verify(nodes, g, adj, pool[:len(cands)], sc)
        e2 = A.evaluate(nodes, true, g2, u)
        row = {'collection': r['collection'], 'dataset': r['dataset'], 'n': r['n'], 'seed': r['seed'], 'base': base, 'missing_before': e0['missing_adj'], 'proposals_total': len(props), 'candidates': len(cands), 'candidates_true_adj': sum((frozenset(ab) in tskel for ab in cands)), 'candidates_true_dir': sum((ab in true for ab in cands)), 'accepted': len(acc), 'accepted_true_adj': sum((frozenset(ab) in tskel for ab in acc)), 'accepted_true_dir': sum((ab in true for ab in acc)), 'f1_arc': e0['f1'], 'f1_verified': e1['f1'], 'f1_unverified': e_all['f1'], 'shd_arc': e0['shd'], 'shd_verified': e1['shd'], 'shd_unverified': e_all['shd'], 'skel_f1_arc': e0['skeleton_f1'], 'skel_f1_verified': e1['skeleton_f1'], 'skel_f1_unverified': e_all['skeleton_f1'], 'ctrl_accepted': len(acc2), 'ctrl_accepted_true_adj': sum((frozenset(ab) in tskel for ab in acc2)), 'f1_ctrl': e2['f1'], 'shd_ctrl': e2['shd']}
        if w is None:
            w = csv.DictWriter(fh, fieldnames=list(row))
            if outp.stat().st_size == 0:
                w.writeheader()
        w.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()})
        fh.flush()
    print(r['dataset'], r['n'], r['seed'], flush=True)
