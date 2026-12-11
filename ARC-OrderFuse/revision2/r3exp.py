import sys, json, random, math, csv, multiprocessing as mp
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_grid as E, arcfuse as A, prior as P
from r2exp import estimate_raw, fuse_with
FLIPS = [0.0, 0.1, 0.2, 0.3, 0.4]

def flip_hc(votes, phi, rng):
    out = {}
    for p in sorted(votes):
        v = dict(votes[p])
        if phi > 0 and v.get('hc', 0) != 0 and rng.random() < phi: v['hc'] = -v['hc']
        out[p] = v
    return out

def arc_variants(votes, pairs):
    a, _ = estimate_raw(votes, {'llm': 0.8, 'pc': 0.75})
    res = {'arc': fuse_with(votes, pairs, a)}
    nv = {p: {s: x for s, x in v.items() if s != 'llm'} for p, v in votes.items()}
    res['boot_only'] = fuse_with(nv, pairs, {'pc': 0.75})
    res['fixedw_0.8'] = fuse_with(votes, pairs, {'llm': 0.8, 'pc': 0.75})
    a2, _ = estimate_raw(votes, {'llm': 0.8, 'pc': 0.75, 'hc': 0.75}, calibrated=())
    res['arc_no_anchor'] = fuse_with(votes, pairs, a2, calibrated=())
    return res, a

def process_corr(path):
    B = E.CFG['B']
    rec = json.loads(Path(path).read_text(encoding='utf-8'))
    if 'nodes' not in rec: return []
    nodes, coll, ds = rec['nodes'], rec['collection'], rec['dataset']
    true = {(a, b) for a, b in E.true_edges(coll, ds) if a in nodes and b in nodes}
    oracle = B.oracle_order_from_edges(nodes, true)
    boot_pc, boot_hc = rec['boot'].get('pc_cl'), rec['boot'].get('hc_bic_lite')
    recs = P.load_orders(E.CFG['priors'], coll, ds, *E.PRIMARY)
    primary = P.consensus_prior(nodes, recs) if recs else None
    meta = dict(variant=rec['variant'], collection=coll, dataset=ds, n=rec['n'], seed=rec['seed'], p=len(nodes))
    settings = []
    if primary is not None: settings.append(('gpt', '', 0, primary))
    for rho in E.RHOS:
        for rep in range(1 if rho in (0.0, 'rev') else 2):
            rng = random.Random(B.stable_int('corrupt', ds, rec['n'], rec['seed'], rho, rep))
            order = E.corrupted_order(nodes, oracle, rho, rng)
            settings.append(('corrupt', rho, rep, {'ordered_nodes': order, 'confidence': 0.75, 'high_confidence_pairs': [], 'source': 'api', 'prompt_mode': 'full'}))
    rows = []
    for base in E.BASES:
        if base not in rec['base']: continue
        d0 = {tuple(e) for e in rec['base'][base]['directed']}; u0 = {frozenset(e) for e in rec['base'][base]['undirected']}
        r0 = dict(meta, base=base, prior='none', rho='', rep=0, flip=0.0, method='data'); r0.update(A.evaluate(nodes, true, d0, u0)); rows.append(r0)
        pairs = A.skeleton_pairs(d0, u0)
        for prior_name, rho, rep, pr in settings:
            votes0 = A.build_votes(pairs, pr, boot_pc=boot_pc, boot_hc=boot_hc)
            flips = FLIPS if (rho in ('', 0.0, 1.0, 'rev') and rep == 0) else [0.0]
            for phi in flips:
                frng = random.Random(B.stable_int('flip', ds, rec['n'], rec['seed'], base, phi))
                votes = flip_hc(votes0, phi, frng)
                res, a = arc_variants(votes, pairs)
                if phi == 0.0:
                    lg = E.legacy_rules(nodes, d0, u0, dict(pr, confidence=0.75) if prior_name == 'corrupt' else pr, base)
                    res['soft_c0.75'] = lg['soft'][:2]
                    if prior_name == 'corrupt':
                        res['conflict_c0.55'] = E.legacy_rules(nodes, d0, u0, dict(pr, confidence=0.55), base)['conflict'][:2]
                for name, (g, u) in res.items():
                    r = dict(meta, base=base, prior=prior_name, rho=rho, rep=rep, flip=phi, method=name)
                    r.update(A.evaluate(nodes, true, g, u))
                    if name == 'arc': r.update(rel_llm=a['llm'], rel_pc=a['pc'])
                    rows.append(r)
    return rows

def process_votes(path):
    rec = json.loads(Path(path).read_text(encoding='utf-8'))
    if 'nodes' not in rec: return []
    nodes, coll, ds = rec['nodes'], rec['collection'], rec['dataset']
    true = {(a, b) for a, b in E.true_edges(coll, ds) if a in nodes and b in nodes}
    boot_pc, boot_hc = rec['boot'].get('pc_cl'), rec['boot'].get('hc_bic_lite')
    recs = P.load_orders(E.CFG['priors'], coll, ds, *E.PRIMARY)
    primary = P.consensus_prior(nodes, recs) if recs else None
    rows = []
    for (a, b) in sorted(true):
        pair = tuple(sorted((a, b))); sgn = 1 if pair == (a, b) else -1
        xpc = A.boot_vote(boot_pc, pair) * sgn; xhc = A.boot_vote(boot_hc, pair) * sgn
        xl = A.llm_vote(dict(primary, _rank={n: i for i, n in enumerate(primary['ordered_nodes'])}), pair) * sgn if primary else float('nan')
        rows.append(dict(variant=rec['variant'], collection=coll, dataset=ds, n=rec['n'], seed=rec['seed'], p=len(nodes), edge=f'{a}->{b}', x_pc=round(xpc, 4), x_hc=round(xhc, 4), x_llm=round(xl, 4)))
    return rows

def main(mode, out_csv, workers=4):
    files = sorted(str(f) for v in ('main', 'tanh_laplace', 'lin_laplace') for f in (ROOT / 'runs' / v).glob('*.json'))
    fn = process_corr if mode == 'corr' else process_votes
    with mp.Pool(workers, initializer=E.init, initargs=(str(ROOT), str(ROOT / 'priors' / 'blind'))) as pool:
        allrows = []
        for rows in pool.imap_unordered(fn, files, chunksize=2): allrows.extend(rows)
    keys = []
    for r in allrows:
        for k in r:
            if k not in keys: keys.append(k)
    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(allrows)
    print('wrote', len(allrows))

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], 4)
