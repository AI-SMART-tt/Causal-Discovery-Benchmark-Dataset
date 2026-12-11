import sys, json, random, csv, multiprocessing as mp
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_grid as E, arcfuse as A, prior as P
from r2exp import estimate_raw, fuse_with

def estimate_hold(votes, a0, hold, k=4.0, iters=8, a_max=0.98, calibrated=('hc',)):
    a = dict(a0); a.update(hold)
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
            lower = 1 - a_max if s == 'llm' else 0.5
            new[s] = max(lower, min(a_max, (num + k * a0[s]) / (den + k)))
        a = new
    return a

def real_acc(votes, tpairs, s):
    num = den = 0.0
    for p, sg in tpairs.items():
        x = votes.get(p, {}).get(s, 0.0)
        if x == 0: continue
        den += abs(x); num += abs(x) * (x * sg > 0)
    return (num / den if den > 0 else 0.5), den

clip = lambda v: max(0.02, min(0.98, v))

def process(path):
    B = E.CFG['B']
    rec = json.loads(Path(path).read_text(encoding='utf-8'))
    if 'nodes' not in rec or rec['variant'] != 'main': return []
    nodes, coll, ds = rec['nodes'], rec['collection'], rec['dataset']
    true = {(a, b) for a, b in E.true_edges(coll, ds) if a in nodes and b in nodes}
    oracle = B.oracle_order_from_edges(nodes, true)
    boot_pc, boot_hc = rec['boot'].get('pc_cl'), rec['boot'].get('hc_bic_lite')
    primary = P.consensus_prior(nodes, P.load_orders(E.CFG['priors'], coll, ds, *E.PRIMARY))
    meta = dict(collection=coll, dataset=ds, n=rec['n'], seed=rec['seed'], p=len(nodes), m=len(true))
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
            a_est, raw = estimate_raw(votes, {'llm': 0.8, 'pc': 0.75})
            rpc, wpc = real_acc(votes, tp, 'pc'); rL, wL = real_acc(votes, tp, 'llm'); rhc, whc = real_acc(votes, tp, 'hc')
            res = {'arc': a_est,
                   'orc_pc': estimate_hold(votes, {'llm': 0.8, 'pc': 0.75}, {'pc': clip(rpc)}),
                   'orc_L': estimate_hold(votes, {'llm': 0.8, 'pc': 0.75}, {'llm': clip(rL)}),
                   'orc_Lpos': estimate_hold(votes, {'llm': 0.8, 'pc': 0.75}, {'llm': clip(max(0.5, rL))}),
                   'orc_both': {'llm': clip(rL), 'pc': clip(rpc)}}
            for name, a in res.items():
                g, u = fuse_with(votes, pairs, a)
                r = dict(meta, base=base, lvl=lvl, rep=rep_i, method=name, a_llm=a['llm'], a_pc=a['pc'],
                         real_L=rL, real_pc=rpc, real_hc=rhc, neff_llm=raw.get('llm', (0, 0))[1])
                r['f1'] = A.evaluate(nodes, true, g, u)['f1']; rows.append(r)
    return rows

if __name__ == '__main__':
    files = sorted(str(f) for f in (ROOT / 'runs' / 'main').glob('*.json'))
    with mp.Pool(4, initializer=E.init, initargs=(str(ROOT), str(ROOT / 'priors' / 'blind'))) as pool:
        rows = [r for rs in pool.imap_unordered(process, files, chunksize=2) for r in rs]
    with open(sys.argv[1], 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print('wrote', len(rows))
