"""R2-5 held-out benchmark: quantities computed afterwards from the saved runs (analysis plan, Section 5 and Amendment 1).
Usage:  python heldout_posthoc.py <work dir> <out prefix> [workers]
Writes  <out prefix>_runs.csv   one row per run x base learner x prior setting x method
        <out prefix>_votes.csv  PC, HC-BIC and GPT votes on every true edge, one row per run x edge
Prior settings and corrupted orders are built exactly as in heldout_eval.py (same seeds). The fusion helpers are
imported from heldout_eval.py, so ARC here runs through the same code path; only the quantities below are added:
  boot_upd          the same bootstrap evidence without the order, a_PC estimated from the data sources
  fixedL_<a>        a_L fixed at 0.5 ... 0.95, a_PC estimated exactly as in boot_upd (matched fixed-weight family)
  arc_k4/k2/k1      ARC with shrinkage strength k = 4 (frozen default), 2 and 1 (Amendment 1, S8)
  real_pc, real_L   vote-weighted direction accuracy of PC and of the order on candidate pairs that are true edges
Reads only <work dir>; writes only the two output files."""
import sys, json, random, csv, multiprocessing as mp
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import heldout_eval as H          # sets ROOT = argv[1] and imports the frozen src/ of the work dir
E, A, P = H.E, H.A, H.P
AL = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
KS = (4.0, 2.0, 1.0)

def settings_for(rec, nodes, true):
    """Same prior settings, in the same way, as heldout_eval.process."""
    B = E.CFG['B']; coll, ds = rec['collection'], rec['dataset']
    oracle = B.oracle_order_from_edges(nodes, true)
    recs = P.load_orders(E.CFG['priors'], coll, ds, *E.PRIMARY)
    primary = P.consensus_prior(nodes, recs) if recs else None
    out = []
    if primary is not None: out.append(('gpt', '', 0, primary))
    nrec = P.load_orders(E.CFG['priors'], coll, ds, 'gpt-5.4-mini', 'blind_names')
    if nrec:
        out.append(('gpt_names', '', 0, P.consensus_prior(nodes, nrec)))
        out.append(('gpt_rankonly', '', 0, {k: v for k, v in primary.items() if k != 'pair_support'}))
    if oracle and rec['variant'] == 'main':
        for rho in E.RHOS:
            for rep in range(1 if rho in (0.0, 'rev') else 2):
                rng = random.Random(B.stable_int('corrupt', ds, rec['n'], rec['seed'], rho, rep))
                order = E.corrupted_order(nodes, oracle, rho, rng)
                out.append(('corrupt', rho, rep, {'ordered_nodes': order, 'confidence': 0.75, 'high_confidence_pairs': [], 'source': 'api', 'prompt_mode': 'full'}))
    return out, primary

def wacc(votes, tpairs, src):
    """Vote-weighted share of correct directions of one source on candidate pairs that are true edges."""
    xs = [votes[p].get(src, 0.0) * s for p, s in tpairs.items() if p in votes and votes[p].get(src, 0.0) != 0]
    tot = sum(abs(x) for x in xs)
    return sum(abs(x) for x in xs if x > 0) / tot if tot > 0 else float('nan')

def process(path):
    rec = json.loads(Path(path).read_text(encoding='utf-8'))
    if 'nodes' not in rec: return [], []
    nodes, coll, ds = rec['nodes'], rec['collection'], rec['dataset']
    true = {(a, b) for a, b in E.true_edges(coll, ds) if a in nodes and b in nodes}
    boot_pc, boot_hc = rec['boot'].get('pc_cl'), rec['boot'].get('hc_bic_lite')
    meta = dict(variant=rec['variant'], collection=coll, dataset=ds, n=rec['n'], seed=rec['seed'], p=len(nodes), m_true=len(true))
    settings, primary = settings_for(rec, nodes, true)
    # votes on every true edge (sign +1 = true direction), independent of the base learner
    vrows = []
    for (a, b) in sorted(true):
        pair = tuple(sorted((a, b))); sgn = 1 if pair == (a, b) else -1
        xl = A.llm_vote(dict(primary, _rank={n: i for i, n in enumerate(primary['ordered_nodes'])}), pair) * sgn if primary else float('nan')
        vrows.append(dict(meta, edge=f'{a}->{b}', x_pc=round(A.boot_vote(boot_pc, pair) * sgn, 4), x_hc=round(A.boot_vote(boot_hc, pair) * sgn, 4), x_llm=round(xl, 4)))
    tpairs = {tuple(sorted(e)): (1 if tuple(sorted(e)) == e else -1) for e in true}
    rows = []
    for base in E.BASES:
        if base not in rec['base']: continue
        d0 = {tuple(e) for e in rec['base'][base]['directed']}
        u0 = {frozenset(e) for e in rec['base'][base]['undirected']}
        pairs = A.skeleton_pairs(d0, u0)
        r0 = dict(meta, base=base, prior='none', rho='', rep=0, method='data'); r0.update(A.evaluate(nodes, true, d0, u0)); rows.append(r0)
        for prior_name, rho, rep, pr in settings:
            votes = A.build_votes(pairs, pr, boot_pc=boot_pc, boot_hc=boot_hc)
            acc = E.order_edge_accuracy(pr['ordered_nodes'], true)
            real = {'real_pc': wacc(votes, tpairs, 'pc'), 'real_L': wacc(votes, tpairs, 'llm')}
            res = {}
            for k in KS:
                a, raw = H.estimate_raw(votes, {'llm': 0.8, 'pc': 0.75}, k=k, a_max=A.DEFAULTS['a_max'])
                num, den = raw.get('llm', (0.0, 0.0))
                res[f'arc_k{k:g}'] = H.fuse_with(votes, pairs, a, abstain=A.DEFAULTS['abstain']) + (
                    {'rel_llm': a['llm'], 'rel_pc': a['pc'], 'neff_llm': den, 'ahat_llm': num / den if den > 0 else float('nan')},)
            nv = {p: {s: x for s, x in v.items() if s != 'llm'} for p, v in votes.items()}
            ad, _ = H.estimate_raw(nv, {'pc': 0.75})
            res['boot_upd'] = H.fuse_with(nv, pairs, ad) + ({'rel_pc_data': ad['pc']},)
            for al in AL:
                res[f'fixedL_{al:g}'] = H.fuse_with(votes, pairs, {'llm': al if al > 0.5 else 0.5 + 1e-12, 'pc': ad['pc']}) + ({},)
            for name, (g, u, aud) in res.items():
                r = dict(meta, base=base, prior=prior_name, rho=rho, rep=rep, method=name, prior_edge_acc=acc)
                r.update(A.evaluate(nodes, true, g, u)); r.update(real); r.update(aud); rows.append(r)
    return rows, vrows

def write(rows, out):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys: keys.append(k)
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)

def main(out_prefix, workers=4):
    files = sorted(str(f) for f in (H.ROOT / 'runs' / 'main').glob('*.json'))
    init = (str(H.ROOT), str(H.ROOT / 'priors' / 'blind'))
    E.init(*init)
    rows, vrows = [], []
    with mp.Pool(workers, initializer=E.init, initargs=init) as pool:
        for i, (r, v) in enumerate(pool.imap_unordered(process, files, chunksize=1)):
            rows.extend(r); vrows.extend(v)
            if i % 20 == 0: print(i, len(rows), flush=True)
    write(rows, f'{out_prefix}_runs.csv'); write(vrows, f'{out_prefix}_votes.csv')
    print('wrote', len(rows), 'rows and', len(vrows), 'votes')

if __name__ == '__main__':
    main(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 4)
