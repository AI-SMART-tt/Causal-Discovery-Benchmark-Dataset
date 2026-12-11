import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = next((p for p in _Path(__file__).resolve().parents if (p / 'src').is_dir()))
_os.chdir(_ROOT)
_sys.path.insert(0, str(_ROOT / 'src'))
for _d in ('tables', 'figures', 'latex', 'tmp'):
    (_ROOT / 'output' / _d).mkdir(parents=True, exist_ok=True)
import argparse
import csv
import json
from pathlib import Path
import arcfuse as A
import baseline as B
import prior as P

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--n', type=int, required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--learner', default='pc_cl', choices=['pc_cl', 'ges_cl', 'hc_bic_lite'])
    ap.add_argument('--variant', default='main')
    ap.add_argument('--model', default='gpt-5.4-mini')
    ap.add_argument('--out', default='')
    ap.add_argument('--k', type=float, default=A.DEFAULTS['k'], help='shrinkage strength of the reliabilities; 4 is the default, other values are for sensitivity analysis')
    o = ap.parse_args()
    run = json.loads(Path('runs', o.variant, f'{o.dataset}__n{o.n}__seed{o.seed}.json').read_text(encoding='utf-8'))
    nodes, coll = (run['nodes'], run['collection'])
    true = {(a, b) for a, b in B.read_edges(Path('data') / coll / o.dataset / 'edges.csv')}
    prior = P.consensus_prior(nodes, P.load_orders(Path('priors/blind'), coll, o.dataset, o.model, 'blind_full'))
    d0 = {tuple(e) for e in run['base'][o.learner]['directed']}
    u0 = {frozenset(e) for e in run['base'][o.learner]['undirected']}
    boot_pc, boot_hc = (run['boot']['pc_cl'], run['boot']['hc_bic_lite'])
    pairs = A.skeleton_pairs(d0, u0)
    votes = A.build_votes(pairs, prior, boot_pc=boot_pc, boot_hc=boot_hc)
    a0 = {'llm': A.DEFAULTS['llm_a0'], 'pc': A.DEFAULTS['data_a0'], 'hc': A.DEFAULTS['data_a0']}
    a, n_eff = A.estimate_reliabilities(votes, a0, k=o.k)
    directed, undirected, audit = A.arc_orient(nodes, d0, u0, prior, boot_pc, boot_hc, k=o.k)
    rows = []
    for pair in sorted(pairs):
        v = votes[pair]
        c = {s: A.contribution(s, x, a) for s, x in v.items()}
        L = sum(c.values())
        p = A.sigmoid(L)
        x, y = pair
        if frozenset(pair) in undirected:
            decision = 'abstain'
        elif (x, y) in directed:
            decision = f'{x}->{y}'
        else:
            decision = f'{y}->{x}'
        preferred = f'{x}->{y}' if p >= 0.5 else f'{y}->{x}'
        if (x, y) in true:
            truth = f'{x}->{y}'
        elif (y, x) in true:
            truth = f'{y}->{x}'
        else:
            truth = 'not adjacent'
        if pair in d0:
            base = f'{x}->{y}'
        elif (y, x) in d0:
            base = f'{y}->{x}'
        else:
            base = 'undirected'
        rows.append({'a': x, 'b': y, 'truth': truth, 'base_learner': base, 'vote_pc': round(v.get('pc', 0.0), 4), 'vote_hc': round(v.get('hc', 0.0), 4), 'vote_llm': round(v.get('llm', 0.0), 4), 'logodds_pc': round(c.get('pc', 0.0), 4), 'logodds_hc': round(c.get('hc', 0.0), 4), 'logodds_llm': round(c.get('llm', 0.0), 4), 'p_a_to_b': round(p, 4), 'conflict': (c.get('pc', 0.0) + c.get('hc', 0.0)) * v.get('llm', 0.0) < 0, 'decision': decision, 'reversed_for_acyclicity': decision not in ('abstain', preferred)})
    print(f'dataset={o.dataset} n={o.n} seed={o.seed} learner={o.learner} variant={o.variant} k={o.k:g}')
    print('estimated reliability: ' + ', '.join((f'{s}={a[s]:.3f}' for s in sorted(a) if s != 'hc')) + ' (hc votes are used as calibrated probabilities)')
    print('summary: ' + ', '.join((f'{k}={v}' for k, v in audit.items())))
    neff, k = float(audit.get('neff_llm', 0) or 0), o.k
    if neff < k:
        print(f'evidence check: n_eff for the order = {neff:.2f} < k = {k:g}. The data gave less weight than the prior, so the '
              f'order reliability stays close to its prior ({A.DEFAULTS["llm_a0"]}) and was not verified by the data. '
              'Orientations that rest on the order are then only as reliable as the order itself.')
    else:
        print(f'evidence check: n_eff for the order = {neff:.2f} >= k = {k:g}. The order reliability was estimated mainly from the data.')
    ktag = '' if o.k == A.DEFAULTS['k'] else f'_k{o.k:g}'
    out = Path(o.out) if o.out else Path('output') / 'tables' / f'explain_{o.dataset}_n{o.n}_seed{o.seed}_{o.learner}{ktag}.csv'
    with out.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    correct = sum((1 for r in rows if r['decision'] == r['truth']))
    print(f'{len(rows)} candidate adjacencies, {correct} oriented as in the true graph; details written to {out}')
if __name__ == '__main__':
    main()
