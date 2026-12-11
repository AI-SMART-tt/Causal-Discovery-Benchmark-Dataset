import sys, json, random, csv, multiprocessing as mp
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_grid as E, arcfuse as A, prior as P
from r2exp import fuse_with
from r6exp import real_acc, clip

def estimate_lb(votes, a0, hold=None, lb=None, k=4.0, iters=8, a_max=0.98, calibrated=('hc',)):
    hold = hold or {}; lb = lb or {}
    a = dict(a0); a.update(hold); raw = {}
    for _ in range(iters):
        new = dict(a)
        for s in a0:
            if s in calibrated or s in hold: continue
            num = den = 0.0
            for v in votes.values():
                x = v.get(s, 0.0)
                if x == 0: continue
                L = sum(A.contribution(o, xo, a, calibrated) for o, xo in v.items() if o != s)
                q = A.sigmoid(L if x > 0 else -L); c = max(q, 1 - q); w = abs(x) * (2 * c - 1)
                if w <= 0: continue
                num += w * ((1.0 if q > 0.5 else 0.0) - (1 - c)); den += w * (2 * c - 1)
            lower = lb.get(s, 1 - a_max if s == 'llm' else 0.5)
            new[s] = max(lower, min(a_max, (num + k * a0[s]) / (den + k))); raw[s] = den
        a = new
    return a, raw

def process(path):
    B = E.CFG['B']
    rec = json.loads(Path(path).read_text(encoding='utf-8'))
    if 'nodes' not in rec or rec['variant'] != 'main': return []
    nodes, coll, ds = rec['nodes'], rec['collection'], rec['dataset']
    true = {(a, b) for a, b in E.true_edges(coll, ds) if a in nodes and b in nodes}
    oracle = B.oracle_order_from_edges(nodes, true)
    boot_pc, boot_hc = rec['boot'].get('pc_cl'), rec['boot'].get('hc_bic_lite')
    primary = P.consensus_prior(nodes, P.load_orders(E.CFG['priors'], coll, ds, *E.PRIMARY))
    meta = dict(collection=coll, dataset=ds, n=rec['n'], seed=rec['seed'], p=len(nodes))
    settings = [('GPT', primary)]
    for rho in E.RHOS:
        for rep in range(1 if rho in (0.0, 'rev') else 2):
            rng = random.Random(B.stable_int('corrupt', ds, rec['n'], rec['seed'], rho, rep))
            settings.append((str(rho), {'ordered_nodes': E.corrupted_order(nodes, oracle, rho, rng), 'confidence': 0.75}))
    tp = {tuple(sorted(e)): (1 if tuple(sorted(e)) == e else -1) for e in true}
    rows = []
    for base in E.BASES:
        if base not in rec['base']: continue
        d0 = {tuple(e) for e in rec['base'][base]['directed']}; u0 = {frozenset(e) for e in rec['base'][base]['undirected']}
        pairs = A.skeleton_pairs(d0, u0)
        for rep_i, (lvl, pr) in enumerate(settings):
            votes = A.build_votes(pairs, pr, boot_pc=boot_pc, boot_hc=boot_hc)
            rpc, _ = real_acc(votes, tp, 'pc')
            res = {'orc_pc_pos': estimate_lb(votes, {'llm': 0.8, 'pc': 0.75}, hold={'pc': clip(max(0.5, rpc))})[0],
                   'arc_pcsigned': estimate_lb(votes, {'llm': 0.8, 'pc': 0.75}, lb={'pc': 0.02})[0]}
            for name, a in res.items():
                g, u = fuse_with(votes, pairs, a)
                r = dict(meta, base=base, lvl=lvl, rep=rep_i, method=name, a_llm=a['llm'], a_pc=a['pc'], real_pc=rpc)
                r['f1'] = A.evaluate(nodes, true, g, u)['f1']; rows.append(r)
    return rows

if __name__ == '__main__':
    files = sorted(str(f) for f in (ROOT / 'runs' / 'main').glob('*.json'))
    with mp.Pool(4, initializer=E.init, initargs=(str(ROOT), str(ROOT / 'priors' / 'blind'))) as pool:
        rows = [r for rs in pool.imap_unordered(process, files, chunksize=2) for r in rs]
    with open(sys.argv[1], 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print('wrote', len(rows))
