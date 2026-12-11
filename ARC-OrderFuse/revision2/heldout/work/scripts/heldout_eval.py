"""R2-5 held-out evaluation with frozen settings. Usage: python heldout_eval.py <work dir> <out_csv> [workers]
Computes data-only, Hard, Soft, Conflict, ARC, bootstrap-only, fixed-weight family, OracleOrder and the corruption grid
from the cached runs in <work dir>/runs/main, using the GPT blind_full (5 listings) and blind_names priors."""
import sys, json, random, math, csv, multiprocessing as mp
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(ROOT / 'src'))
import evaluate_grid as E
import arcfuse as A
import prior as P

FIXED_AL = [0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
Z_GUARD = [1.0, 1.645, 1.96]

def estimate_raw(votes, a0, k=4.0, iters=8, a_max=0.98, calibrated=('hc',)):
    """Copy of A.estimate_reliabilities that also returns the unshrunk
    weighted agreement (num, den) of each estimated source."""
    a = dict(a0); raw = {}
    for _ in range(iters):
        new = dict(a)
        for s in a0:
            if s in calibrated: continue
            num = den = 0.0
            for v in votes.values():
                x = v.get(s, 0.0)
                if x == 0: continue
                L = sum(A.contribution(o, xo, a, calibrated) for o, xo in v.items() if o != s)
                q = A.sigmoid(L if x > 0 else -L); c = max(q, 1 - q)
                w = abs(x) * (2 * c - 1)
                if w <= 0: continue
                num += w * ((1.0 if q > 0.5 else 0.0) - (1 - c)); den += w * (2 * c - 1)
            lower = 1 - a_max if s == 'llm' else 0.5
            new[s] = max(lower, min(a_max, (num + k * a0[s]) / (den + k)))
            raw[s] = (num, den)
        a = new
    return a, raw

def fuse_with(votes, pairs, a, abstain=0.05, calibrated=('hc',)):
    items, und = [], set()
    for pair in pairs:
        v = votes[pair]
        L = sum(A.contribution(s, x, a, calibrated) for s, x in v.items())
        p = A.sigmoid(L)
        if abs(p - 0.5) < abstain:
            und.add(frozenset(pair)); continue
        items.append({'a': pair[0], 'b': pair[1], 'p': p, 'margin': abs(p - 0.5)})
    d, _ = A.greedy_acyclic(items)
    return d, und

def soft_boot(votes, pairs, conf, lam=0.7, a_pc=0.75):
    """Soft fusion f=(1-lam)d+lam*q, with d from the same bootstrap evidence as ARC."""
    items = []
    for pair in pairs:
        v = votes[pair]
        dL = A.contribution('pc', v.get('pc', 0.0), {'pc': a_pc}) + A.contribution('hc', v.get('hc', 0.0), {})
        d = A.sigmoid(dL)
        x = v['llm']
        q = 0.5 + (conf - 0.5) * x  # x in [-1,1]
        f = (1 - lam) * d + lam * q
        items.append({'a': pair[0], 'b': pair[1], 'p': f, 'margin': abs(f - 0.5)})
    d, _ = A.greedy_acyclic(items)
    return d, set()

def methods_for(nodes, d0, u0, prior, boot_pc, boot_hc, conf):
    out = {}
    pairs = A.skeleton_pairs(d0, u0)
    votes = A.build_votes(pairs, prior, boot_pc=boot_pc, boot_hc=boot_hc)
    a0 = {'llm': 0.8, 'pc': 0.75}
    # ARC (reference, recomputed) and its estimated reliabilities
    a, raw = estimate_raw(votes, a0)
    out['arc'] = fuse_with(votes, pairs, a) + ({'rel_llm': a['llm'], 'rel_pc': a['pc'], 'neff_llm': raw.get('llm', (0, 0))[1]},)
    # same evidence, no prior
    nv = {p: {s: x for s, x in v.items() if s != 'llm'} for p, v in votes.items()}
    out['boot_only'] = fuse_with(nv, pairs, {'pc': 0.75}) + ({},)
    # fixed-weight log-odds family: identical evidence and prior representation, no reliability update
    for al in FIXED_AL:
        out[f'fixedw_{al:g}'] = fuse_with(votes, pairs, {'llm': al, 'pc': 0.75}) + ({},)
    # fixed weight with PC reliability still estimated (isolates the order-reliability update)
    a_pc_only, _ = estimate_raw({p: {s: x for s, x in v.items()} for p, v in votes.items()}, a0)
    out['fixedL_estPC'] = fuse_with(votes, pairs, {'llm': 0.8, 'pc': a['pc']}) + ({},)
    # soft/conflict-style convex fusion with bootstrap evidence
    for c in (0.55, 0.75):
        out[f'softboot_c{c:g}'] = soft_boot(votes, pairs, c) + ({},)
    # guarded ARC: mute the order when its unshrunk agreement is not distinguishable from 1/2
    num, den = raw.get('llm', (0.0, 0.0))
    ahat = num / den if den > 0 else 0.5
    for zg in Z_GUARD:
        se = math.sqrt(max(ahat * (1 - ahat), 1e-6) / den) if den > 0 else float('inf')
        ag = dict(a)
        if not (abs(ahat - 0.5) > zg * se): ag['llm'] = 0.5
        out[f'arc_guard{zg:g}'] = fuse_with(votes, pairs, ag) + ({'ahat_llm': ahat, 'neff_llm': den, 'muted': int(ag['llm'] == 0.5)},)
    # neutral prior for the order reliability
    a_n, _ = estimate_raw(votes, {'llm': 0.5 + 1e-9, 'pc': 0.75})
    out['arc_a0L_0.5'] = fuse_with(votes, pairs, a_n) + ({},)
    return out

def process(path):
    B = E.CFG['B']
    rec = json.loads(Path(path).read_text(encoding='utf-8'))
    if 'nodes' not in rec: return []
    nodes, coll, ds = rec['nodes'], rec['collection'], rec['dataset']
    true = {(a, b) for a, b in E.true_edges(coll, ds) if a in nodes and b in nodes}
    oracle = B.oracle_order_from_edges(nodes, true)
    boot_pc, boot_hc = rec['boot'].get('pc_cl'), rec['boot'].get('hc_bic_lite')
    recs = P.load_orders(E.CFG['priors'], coll, ds, *E.PRIMARY)
    primary = P.consensus_prior(nodes, recs) if recs else None
    meta = dict(variant=rec['variant'], collection=coll, dataset=ds, n=rec['n'], seed=rec['seed'], p=len(nodes), m_true=len(true))
    rows = []
    settings = []
    if primary is not None:
        settings.append(('gpt', '', 0, primary, primary['ordered_nodes']))
    nrec = P.load_orders(E.CFG['priors'], coll, ds, 'gpt-5.4-mini', 'blind_names')
    if nrec:
        np_ = P.consensus_prior(nodes, nrec); settings.append(('gpt_names', '', 0, np_, np_['ordered_nodes']))
        # mean-rank representation of the same GPT prior (no pairwise support)
        settings.append(('gpt_rankonly', '', 0, {k: v for k, v in primary.items() if k != 'pair_support'}, primary['ordered_nodes']))
    if oracle and rec['variant'] == 'main':
        for rho in E.RHOS:
            for rep in range(1 if rho in (0.0, 'rev') else 2):
                rng = random.Random(B.stable_int('corrupt', ds, rec['n'], rec['seed'], rho, rep))
                order = E.corrupted_order(nodes, oracle, rho, rng)
                pr = {'ordered_nodes': order, 'confidence': 0.75, 'high_confidence_pairs': [], 'source': 'api', 'prompt_mode': 'full'}
                settings.append(('corrupt', rho, rep, pr, order))
    for base in E.BASES:
        if base not in rec['base']: continue
        d0 = {tuple(e) for e in rec['base'][base]['directed']}
        u0 = {frozenset(e) for e in rec['base'][base]['undirected']}
        r0 = dict(meta, base=base, prior='none', rho='', rep=0, method='data'); r0.update(A.evaluate(nodes, true, d0, u0)); rows.append(r0)
        for prior_name, rho, rep, pr, order in settings:
            acc = E.order_edge_accuracy(order, true)
            ms = methods_for(nodes, d0, u0, pr, boot_pc, boot_hc, 0.75)
            if prior_name in ('gpt', 'gpt_names'):
                lg = E.legacy_rules(nodes, d0, u0, pr, base)
                for nm in ('soft', 'conflict'):
                    g_, u_, _ = lg[nm]; ms[nm] = (g_, u_, {})
                ms['hard_skeleton'] = (A.orient_by_order(d0, u0, order), set(), {})
            if prior_name == 'corrupt':
                for cc in (0.55, 0.75):
                    lg = E.legacy_rules(nodes, d0, u0, dict(pr, confidence=cc), base)
                    for nm in ('soft', 'conflict'):
                        g_, u_, _ = lg[nm]; ms[f'legacy_{nm}_c{cc:g}'] = (g_, u_, {})
            for name, (g, u, aud) in ms.items():
                r = dict(meta, base=base, prior=prior_name, rho=rho, rep=rep, method=name, prior_edge_acc=acc)
                r.update(A.evaluate(nodes, true, g, u)); r.update(aud); rows.append(r)
    return rows

def main(run_dir, out_csv, workers=4):
    files = sorted(Path(run_dir).glob('*.json'))
    import evaluate_grid  # noqa
    E.init(str(ROOT), str(ROOT / 'priors' / 'blind'))
    with mp.Pool(workers, initializer=E.init, initargs=(str(ROOT), str(ROOT / 'priors' / 'blind'))) as pool:
        allrows = []
        for i, rows in enumerate(pool.imap_unordered(process, [str(f) for f in files], chunksize=2)):
            allrows.extend(rows)
            if i % 50 == 0: print(i, len(allrows), flush=True)
    keys = []
    for r in allrows:
        for k in r:
            if k not in keys: keys.append(k)
    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(allrows)
    print('wrote', len(allrows))

if __name__ == '__main__':
    main(str(ROOT / 'runs' / 'main'), sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 4)
