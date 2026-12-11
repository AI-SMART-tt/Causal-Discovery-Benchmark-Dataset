import sys, json, random, csv, multiprocessing as mp
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_grid as E, arcfuse as A, prior as P
from r2exp import estimate_raw, fuse_with
from r4exp import arc_run, drop_llm
AL = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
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
    rows = []
    for base in E.BASES:
        if base not in rec['base']: continue
        d0 = {tuple(e) for e in rec['base'][base]['directed']}; u0 = {frozenset(e) for e in rec['base'][base]['undirected']}
        pairs = A.skeleton_pairs(d0, u0)
        for lvl, pr in settings:
            votes = A.build_votes(pairs, pr, boot_pc=boot_pc, boot_hc=boot_hc)
            nv = drop_llm(votes)
            ad, _ = estimate_raw(nv, {'pc': 0.75})
            res = {}
            for al in AL:
                res[f'fixedL_{al:g}'] = fuse_with(votes, pairs, {'llm': al if al > 0.5 else 0.5 + 1e-12, 'pc': ad['pc']})
            for a0 in (0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9):
                for k in (1.0, 2.0, 4.0, 8.0):
                    g, u, a, raw = arc_run(votes, pairs, a0L=a0, k=k)
                    res[f'arc_a{a0:g}_k{k:g}'] = (g, u)
            for name, (g, u) in res.items():
                r = dict(meta, base=base, lvl=lvl, method=name); r.update(A.evaluate(nodes, true, g, u)); rows.append({k: r[k] for k in ('collection','dataset','n','seed','p','base','lvl','method','f1')})
    return rows
if __name__ == '__main__':
    files = sorted(str(f) for f in (ROOT / 'runs' / 'main').glob('*.json'))
    with mp.Pool(4, initializer=E.init, initargs=(str(ROOT), str(ROOT / 'priors' / 'blind'))) as pool:
        rows = [r for rs in pool.imap_unordered(process, files, chunksize=2) for r in rs]
    with open(sys.argv[1], 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print('wrote', len(rows))
