import sys, json, random, csv, multiprocessing as mp
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_grid as E, arcfuse as A, prior as P
from r2exp import fuse_with
REF = {'pc': ('llm',), 'llm': ('hc',)}
SPLIT = ROOT / 'revision2' / 'splitruns'

def estimate_ref(votes, a0, ref, k=4.0, iters=8, a_max=0.98, calibrated=('hc',)):
    a = dict(a0)
    for _ in range(iters):
        new = dict(a)
        for s in a0:
            if s in calibrated: continue
            num = den = 0.0
            for v in votes.values():
                x = v.get(s, 0.0)
                if x == 0: continue
                L = sum(A.contribution(o, xo, a, calibrated) for o, xo in v.items() if o != s and (ref is None or o in ref[s]))
                q = A.sigmoid(L if x > 0 else -L); c = max(q, 1 - q); w = abs(x) * (2 * c - 1)
                if w <= 0: continue
                num += w * ((1.0 if q > 0.5 else 0.0) - (1 - c)); den += w * (2 * c - 1)
            lower = 1 - a_max if s == 'llm' else 0.5
            new[s] = max(lower, min(a_max, (num + k * a0[s]) / (den + k)))
        a = new
    return a

def process(path):
    B = E.CFG['B']
    rec = json.loads(Path(path).read_text(encoding='utf-8'))
    if 'nodes' not in rec: return []
    nodes, coll, ds = rec['nodes'], rec['collection'], rec['dataset']
    true = {(a, b) for a, b in E.true_edges(coll, ds) if a in nodes and b in nodes}
    oracle = B.oracle_order_from_edges(nodes, true)
    sp = SPLIT / rec['variant'] / Path(path).name
    boots = {'shared': (rec['boot'].get('pc_cl'), rec['boot'].get('hc_bic_lite'))}
    if sp.exists():
        s = json.loads(sp.read_text())['boot']
        boots['indep_idx'] = (s['pc_indep'], rec['boot'].get('hc_bic_lite'))
        boots['split'] = (s['pc_split'], s['hc_split'])
    recs = P.load_orders(E.CFG['priors'], coll, ds, *E.PRIMARY)
    primary = P.consensus_prior(nodes, recs) if recs else None
    meta = dict(variant=rec['variant'], collection=coll, dataset=ds, n=rec['n'], seed=rec['seed'], p=len(nodes), has_split=int(sp.exists()))
    settings = [('gpt', '', primary)] if primary else []
    for rho in (0.0, 0.5, 1.0, 'rev'):
        rng = random.Random(B.stable_int('corrupt', ds, rec['n'], rec['seed'], rho, 0))
        settings.append(('corrupt', rho, {'ordered_nodes': E.corrupted_order(nodes, oracle, rho, rng), 'confidence': 0.75}))
    rows = []
    for base in E.BASES:
        if base not in rec['base']: continue
        d0 = {tuple(e) for e in rec['base'][base]['directed']}; u0 = {frozenset(e) for e in rec['base'][base]['undirected']}
        pairs = A.skeleton_pairs(d0, u0)
        r0 = dict(meta, base=base, prior='none', rho='', boots='', method='data'); r0.update(A.evaluate(nodes, true, d0, u0)); rows.append(r0)
        for bname, (bpc, bhc) in boots.items():
            for pn, rho, pr in settings:
                votes = A.build_votes(pairs, pr, boot_pc=bpc, boot_hc=bhc)
                a0 = {'llm': 0.8, 'pc': 0.75}
                res = {}
                a = estimate_ref(votes, a0, None); res['arc'] = (fuse_with(votes, pairs, a), a)
                ad = estimate_ref(votes, a0, REF); res['arc_decor'] = (fuse_with(votes, pairs, ad), ad)
                nv = {p: {s: x for s, x in v.items() if s != 'llm'} for p, v in votes.items()}
                res['boot_only'] = (fuse_with(nv, pairs, {'pc': 0.75}), {})
                for name, ((g, u), aa) in res.items():
                    r = dict(meta, base=base, prior=pn, rho=rho, boots=bname, method=name, rel_pc=aa.get('pc'), rel_llm=aa.get('llm'))
                    r.update(A.evaluate(nodes, true, g, u)); rows.append(r)
    return rows

if __name__ == '__main__':
    files = sorted(str(f) for f in (ROOT / 'runs' / 'main').glob('*.json'))
    with mp.Pool(int(sys.argv[2]), initializer=E.init, initargs=(str(ROOT), str(ROOT / 'priors' / 'blind'))) as pool:
        rows = [r for rs in pool.imap_unordered(process, files, chunksize=2) for r in rs]
    keys = []
    for r in rows:
        for k in r:
            if k not in keys: keys.append(k)
    with open(sys.argv[1], 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print('wrote', len(rows))
