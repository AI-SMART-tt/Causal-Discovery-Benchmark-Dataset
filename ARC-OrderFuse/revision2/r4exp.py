import sys, json, random, math, csv, multiprocessing as mp
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_grid as E, arcfuse as A, prior as P
from r2exp import estimate_raw, fuse_with

def arc_run(votes, pairs, a0L=0.8, a0PC=0.75, k=4.0, delta=0.05, amax=None):
    old = A.DEFAULTS['a_max']
    if amax is not None: A.DEFAULTS['a_max'] = amax
    try:
        a, raw = estimate_raw(votes, {'llm': a0L, 'pc': a0PC}, k=k, a_max=A.DEFAULTS['a_max'])
        g, u = fuse_with(votes, pairs, a, abstain=delta)
    finally:
        A.DEFAULTS['a_max'] = old
    return g, u, a, raw

def drop_llm(votes): return {p: {s: x for s, x in v.items() if s != 'llm'} for p, v in votes.items()}

def order_from_flips(nodes, true, oracle, flips):
    pos = {n: i for i, n in enumerate(oracle)}
    keep = [(a, b) for a, b in true if (a, b) not in flips]
    directed = set(keep); done = 0
    for a, b in sorted(flips, key=lambda e: (pos[e[0]], pos[e[1]])):
        if not A.has_path(directed, a, b):
            directed.add((b, a)); done += 1

    indeg = {n: 0 for n in nodes}; ch = {n: [] for n in nodes}
    for a, b in directed: indeg[b] += 1; ch[a].append(b)
    import heapq
    h = [(pos[n], n) for n in nodes if indeg[n] == 0]; heapq.heapify(h); out = []
    while h:
        _, n = heapq.heappop(h); out.append(n)
        for c in ch[n]:
            indeg[c] -= 1
            if indeg[c] == 0: heapq.heappush(h, (pos[c], c))
    return out, done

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

    def tvote(boot, a, b):
        pair = tuple(sorted((a, b))); return A.boot_vote(boot, pair) * (1 if pair == (a, b) else -1)
    hcv = {e: tvote(boot_hc, *e) for e in true}
    order_pr = lambda o: {'ordered_nodes': o, 'confidence': 0.75, 'high_confidence_pairs': [], 'source': 'api', 'prompt_mode': 'full'}
    settings = [('gpt', '', primary)]
    for rho in E.RHOS:
        for rep in range(1 if rho in (0.0, 'rev') else 2):
            rng = random.Random(B.stable_int('corrupt', ds, rec['n'], rec['seed'], rho, rep))
            settings.append((f'rho_{rho}_r{rep}', rho, order_pr(E.corrupted_order(nodes, oracle, rho, rng))))

    m30 = max(1, round(0.3 * len(true)))
    srt = sorted(true, key=lambda e: (abs(hcv[e]), e))
    rngc = random.Random(B.stable_int('mech', ds, rec['n'], rec['seed']))
    mech = {'weakest30': set(srt[:m30]), 'strongest30': set(srt[-m30:]), 'random30': set(rngc.sample(sorted(true), m30)),
            'anchor_wrong': {e for e in true if hcv[e] < 0}}
    for name, fl in mech.items():
        o, done = order_from_flips(nodes, true, oracle, fl)
        settings.append((f'mech_{name}', '', dict(order_pr(o), _flips_done=done)))
    k0 = int(len(nodes) * 0.5); st = rngc.randrange(0, len(nodes) - k0 + 1)
    blk = oracle[:st] + list(reversed(oracle[st:st + k0])) + oracle[st + k0:]
    settings.append(('mech_block50', '', order_pr(blk)))
    rows = []
    for base in E.BASES:
        if base not in rec['base']: continue
        d0 = {tuple(e) for e in rec['base'][base]['directed']}; u0 = {frozenset(e) for e in rec['base'][base]['undirected']}
        pairs = A.skeleton_pairs(d0, u0)
        r0 = dict(meta, base=base, setting='none', method='data'); r0.update(A.evaluate(nodes, true, d0, u0)); rows.append(r0)
        tpairs = {tuple(sorted(e)): (1 if tuple(sorted(e)) == e else -1) for e in true}
        for sname, rho, pr in settings:
            votes = A.build_votes(pairs, pr, boot_pc=boot_pc, boot_hc=boot_hc)
            acc = E.order_edge_accuracy(pr['ordered_nodes'], true)
            res = {}
            g, u, a, raw = arc_run(votes, pairs)
            sumhc = sum(abs(v.get('hc', 0)) for v in votes.values())
            res['arc'] = (g, u, {'rel_llm': a['llm'], 'rel_pc': a['pc'], 'neff_llm': raw.get('llm', (0, 0))[1], 'neff_pc': raw.get('pc', (0, 0))[1], 'sum_abs_hc': sumhc, 'n_pairs': len(pairs)})
            nv = drop_llm(votes)
            res['boot_only'] = fuse_with(nv, pairs, {'pc': 0.75}) + ({},)
            res['fixedw_0.8'] = fuse_with(votes, pairs, {'llm': 0.8, 'pc': 0.75}) + ({},)
            lg = E.legacy_rules(nodes, d0, u0, dict(pr, confidence=0.75) if sname != 'gpt' else pr, base)
            res['soft'] = lg['soft'][:2] + ({},)
            if sname != 'gpt':
                res['conflict_c0.55'] = E.legacy_rules(nodes, d0, u0, dict(pr, confidence=0.55), base)['conflict'][:2] + ({},)
            main_grid = sname == 'gpt' or sname.startswith('rho_')
            if main_grid:

                aa, _ = estimate_raw(nv, {'pc': 0.75}); res['boot_upd'] = fuse_with(nv, pairs, aa) + ({},)
                res['boot_hc'] = fuse_with({p: {'hc': v.get('hc', 0)} for p, v in votes.items()}, pairs, {}) + ({},)
                res['boot_pc'] = fuse_with({p: {'pc': v.get('pc', 0)} for p, v in votes.items()}, pairs, {'pc': 0.75}) + ({},)

                for v_ in (0.6, 0.65, 0.7, 0.75, 0.85, 0.9): res[f'hp_a0L_{v_:g}'] = arc_run(votes, pairs, a0L=v_)[:2] + ({},)
                for v_ in (0.6, 0.65, 0.7, 0.8, 0.85): res[f'hp_a0PC_{v_:g}'] = arc_run(votes, pairs, a0PC=v_)[:2] + ({},)
                for v_ in (1.0, 2.0, 8.0, 16.0): res[f'hp_k_{v_:g}'] = arc_run(votes, pairs, k=v_)[:2] + ({},)
                for v_ in (0.0, 0.02, 0.1): res[f'hp_delta_{v_:g}'] = arc_run(votes, pairs, delta=v_)[:2] + ({},)
                for v_ in (0.9, 0.95, 0.99): res[f'hp_amax_{v_:g}'] = arc_run(votes, pairs, amax=v_)[:2] + ({},)

            if sname in ('gpt', 'rho_1.0_r0', 'rho_rev_r0'):
                for psi in (0.5, 1.0):
                    rngd = random.Random(B.stable_int('shared', ds, rec['n'], rec['seed'], base, psi))
                    v2 = {}
                    for p, v in votes.items():
                        v = dict(v)
                        if p in tpairs and v.get('hc', 0) * tpairs[p] < 0 and rngd.random() < psi: v['pc'] = v['hc']
                        v2[p] = v
                    g2, u2, a2, _ = arc_run(v2, pairs)
                    tp = [(v2[p].get('pc', 0) * s, v2[p].get('hc', 0) * s) for p, s in tpairs.items() if p in v2 and v2[p].get('pc', 0) != 0]
                    racc = sum(abs(x) for x, _ in tp if x > 0) / max(sum(abs(x) for x, _ in tp), 1e-9)
                    res[f'shared_{psi:g}_arc'] = (g2, u2, {'rel_pc': a2['pc'], 'rel_llm': a2['llm'], 'real_pc': racc})
                    res[f'shared_{psi:g}_boot'] = fuse_with(drop_llm(v2), pairs, {'pc': 0.75}) + ({},)
                tp = [(votes[p].get('pc', 0) * s) for p, s in tpairs.items() if p in votes and votes[p].get('pc', 0) != 0]
                res['arc'][2]['real_pc'] = sum(abs(x) for x in tp if x > 0) / max(sum(abs(x) for x in tp), 1e-9)
            for name, (g, u, aud) in res.items():
                r = dict(meta, base=base, setting=sname, rho=rho, method=name, order_acc=acc, flips_done=pr.get('_flips_done', ''))
                r.update(A.evaluate(nodes, true, g, u)); r.update(aud); rows.append(r)
    return rows

if __name__ == '__main__':
    files = sorted(str(f) for f in (ROOT / 'runs' / 'main').glob('*.json'))
    with mp.Pool(4, initializer=E.init, initargs=(str(ROOT), str(ROOT / 'priors' / 'blind'))) as pool:
        rows = [r for rs in pool.imap_unordered(process, files, chunksize=2) for r in rs]
    keys = []
    for r in rows:
        for k in r:
            if k not in keys: keys.append(k)
    with open(sys.argv[1], 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print('wrote', len(rows))
