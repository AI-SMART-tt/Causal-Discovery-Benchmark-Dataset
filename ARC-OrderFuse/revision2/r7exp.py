import sys, json, random, csv, multiprocessing as mp
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_grid as E, arcfuse as A, prior as P
from r2exp import estimate_raw, fuse_with
from r4exp import arc_run, drop_llm, order_from_flips
from r3exp import flip_hc
KS = (4.0, 2.0, 1.0)
ALTS = {'gpt_blind_single': None, 'gpt_anon_consensus': ('gpt-5.4-mini', 'anon_full'), 'gpt_names_consensus': ('gpt-5.4-mini', 'blind_names'),
        'gpt_named_single': ('gpt-5.4-mini', 'named_full'), 'deepseek_blind_consensus': ('deepseek-v4-flash', 'blind_full'),
        'gemini_blind_consensus': ('gemini-2.5-flash-lite', 'blind_full'), 'gpt_blind_consensus': E.PRIMARY}

def process(path):
    B = E.CFG['B']
    rec = json.loads(Path(path).read_text(encoding='utf-8'))
    if 'nodes' not in rec: return []
    nodes, coll, ds, var = rec['nodes'], rec['collection'], rec['dataset'], rec['variant']
    true = {(a, b) for a, b in E.true_edges(coll, ds) if a in nodes and b in nodes}
    oracle = B.oracle_order_from_edges(nodes, true)
    boot_pc, boot_hc = rec['boot'].get('pc_cl'), rec['boot'].get('hc_bic_lite')
    meta = dict(variant=var, collection=coll, dataset=ds, n=rec['n'], seed=rec['seed'], p=len(nodes))
    op = lambda o: {'ordered_nodes': o, 'confidence': 0.75, 'high_confidence_pairs': [], 'source': 'api', 'prompt_mode': 'full'}
    settings = []
    for pn, spec in ALTS.items():
        if spec is None:
            recs = P.load_orders(E.CFG['priors'], coll, ds, *E.PRIMARY); pr = P.consensus_prior(nodes, recs[:1]) if recs else None
        else:
            recs = P.load_orders(E.CFG['priors'], coll, ds, *spec); pr = P.consensus_prior(nodes, recs) if recs else None
        if pr is not None: settings.append(('prior', pn, pr))
    lf = E.CFG['legacy'] / coll / ds / 'gpt-5.4-mini__full__order.json'
    if lf.exists():
        lp = json.loads(lf.read_text(encoding='utf-8')); lp['ordered_nodes'] = B.restrict_order_to_nodes(lp['ordered_nodes'], nodes)
        settings.append(('prior', 'gpt_original_prompt', lp))
    for rho in E.RHOS:
        for rep in range(1 if rho in (0.0, 'rev') else 2):
            rng = random.Random(B.stable_int('corrupt', ds, rec['n'], rec['seed'], rho, rep))
            settings.append(('corrupt', f'{rho}|{rep}', op(E.corrupted_order(nodes, oracle, rho, rng))))
    if var == 'main':
        tv = {}
        rngc = random.Random(B.stable_int('mech', ds, rec['n'], rec['seed']))
        m30 = max(1, round(0.3 * len(true)))
        def tvote(boot, a, b):
            pair = tuple(sorted((a, b))); return A.boot_vote(boot, pair) * (1 if pair == (a, b) else -1)
        hcv = {e: tvote(boot_hc, *e) for e in true}
        srt = sorted(true, key=lambda e: (abs(hcv[e]), e))
        mech = {'weakest30': set(srt[:m30]), 'strongest30': set(srt[-m30:]), 'random30': set(rngc.sample(sorted(true), m30)), 'anchor_wrong': {e for e in true if hcv[e] < 0}}
        for name, fl in mech.items():
            settings.append(('mech', name, op(order_from_flips(nodes, true, oracle, fl)[0])))
        k0 = int(len(nodes) * 0.5); st = rngc.randrange(0, len(nodes) - k0 + 1)
        settings.append(('mech', 'block50', op(oracle[:st] + list(reversed(oracle[st:st + k0])) + oracle[st + k0:])))
    rows = []
    for base in E.BASES:
        if base not in rec['base']: continue
        d0 = {tuple(e) for e in rec['base'][base]['directed']}; u0 = {frozenset(e) for e in rec['base'][base]['undirected']}
        pairs = A.skeleton_pairs(d0, u0)
        r0 = dict(meta, base=base, family='none', level='', method='data', flip=0.0); r0.update(A.evaluate(nodes, true, d0, u0)); rows.append(r0)
        for fam, lvl, pr in settings:
            votes0 = A.build_votes(pairs, pr, boot_pc=boot_pc, boot_hc=boot_hc)
            acc = E.order_edge_accuracy(pr['ordered_nodes'], true)
            stress = fam == 'corrupt' and lvl in ('1.0|0', 'rev|0') or (fam == 'prior' and lvl == 'gpt_blind_consensus')
            for phi in ((0.0, 0.2, 0.4) if (stress and var == 'main') else (0.0,)):
                votes = flip_hc(votes0, phi, random.Random(B.stable_int('flip', ds, rec['n'], rec['seed'], base, phi))) if phi else votes0
                res = {}
                for k in KS:
                    g, u, a, raw = arc_run(votes, pairs, k=k)
                    res[f'arc_k{k:g}'] = (g, u, {'rel_llm': a['llm'], 'neff_llm': raw.get('llm', (0, 0))[1]})
                nv = drop_llm(votes); ad, _ = estimate_raw(nv, {'pc': 0.75})
                res['boot_upd'] = fuse_with(nv, pairs, ad) + ({},)
                if phi == 0.0 and fam in ('prior', 'corrupt'):
                    lg = E.legacy_rules(nodes, d0, u0, pr, base)
                    res['soft'] = lg['soft'][:2] + ({},)
                    if fam == 'prior': res['hard_skeleton'] = (A.orient_by_order(d0, u0, pr['ordered_nodes']), set(), {})
                for name, (g, u, aud) in res.items():
                    r = dict(meta, base=base, family=fam, level=lvl, method=name, flip=phi, order_acc=acc)
                    r.update(A.evaluate(nodes, true, g, u)); r.update(aud); rows.append(r)
    return rows

if __name__ == '__main__':
    files = sorted(str(f) for v in ('main', 'tanh_laplace', 'lin_laplace') for f in (ROOT / 'runs' / v).glob('*.json'))
    with mp.Pool(4, initializer=E.init, initargs=(str(ROOT), str(ROOT / 'priors' / 'blind'))) as pool:
        rows = [r for rs in pool.imap_unordered(process, files, chunksize=2) for r in rs]
    keys = []
    for r in rows:
        for k in r:
            if k not in keys: keys.append(k)
    with open(sys.argv[1], 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print('wrote', len(rows))
