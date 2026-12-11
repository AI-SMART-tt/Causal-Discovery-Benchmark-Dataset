from __future__ import annotations
import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = next((p for p in _Path(__file__).resolve().parents if (p / 'src').is_dir()))
_os.chdir(_ROOT)
_sys.path.insert(0, str(_ROOT / 'src'))
for _d in ('tables', 'figures', 'latex', 'tmp'):
    (_ROOT / 'output' / _d).mkdir(parents=True, exist_ok=True)
import argparse, csv, importlib.util, math, os, subprocess, sys, time, warnings
from pathlib import Path
HERE = Path(__file__).resolve().parent
CODE = Path('.')
OUT = Path('output') / 'strong_baselines' / 'runs'
ALGS = ['notears_castle', 'golem_castle', 'dagma_linear', 'dag_gnn_castle', 'gran_dag_castle', 'fci_cl', 'resit_lingam', 'notears_linear_lite', 'golem_linear_lite', 'cam_uv_lingam', 'direct_lingam', 'ica_lingam']
STD_ALGS = ['dagma_linear', 'golem_castle']
NEEDS = {'notears_castle': ['castle', 'torch'], 'golem_castle': ['castle', 'torch'], 'dag_gnn_castle': ['castle', 'torch'], 'gran_dag_castle': ['castle', 'torch'], 'dagma_linear': ['dagma', 'torch'], 'resit_lingam': ['lingam', 'sklearn'], 'cam_uv_lingam': ['lingam'], 'direct_lingam': ['lingam'], 'ica_lingam': ['lingam'], 'fci_cl': ['causallearn']}

def standardise(headers, rows):
    cols = {h: [float(r[h]) for r in rows] for h in headers}
    stats = {}
    for h, v in cols.items():
        m = sum(v) / len(v)
        s = math.sqrt(sum(((x - m) ** 2 for x in v)) / len(v)) or 1.0
        stats[h] = (m, s)
    return [{h: f'{(float(r[h]) - stats[h][0]) / stats[h][1]:.8f}' for h in headers} for r in rows]

def run_task(task):
    warnings.filterwarnings('ignore')
    import logging
    logging.disable(logging.INFO)
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    import baseline as B, strong_baselines as S, run_grid as G, arcfuse as A
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass
    G.CODE = CODE
    ds, n, seed, variant, algs = (task['ds'], task['n'], task['seed'], task['variant'], task['algs'])
    out = OUT / variant / f"{ds['dataset']}__n{n}__seed{seed}.csv"
    args = S.build_parser().parse_args([])
    h, rows, dt = G.load_data(ds, n, seed, variant)
    true = {(a, b) for a, b in B.read_edges(CODE / 'data' / ds['path'] / 'edges.csv') if a in h and b in h}
    rows_std = None
    recs, t0 = ([], time.time())
    for alg, std in [(a, False) for a in algs] + [(a, True) for a in algs if a in STD_ALGS]:
        name = alg + ('_std' if std else '')
        rec = {'variant': variant, 'collection': ds['collection'], 'dataset': ds['dataset'], 'n': n, 'seed': seed, 'method': name, 'status': 'ok', 'error': ''}
        t = time.time()
        try:
            if std and rows_std is None:
                rows_std = standardise(h, rows)
            r = S.run_strong_algorithm(alg, h, rows_std if std else rows, dt, args, seed)
            rec.update(A.evaluate(h, true, r['directed_edges'], r['undirected_edges']))
        except Exception as exc:
            rec['status'] = 'skipped' if exc.__class__.__name__ == 'AlgorithmSkip' else 'error'
            rec['error'] = repr(exc)[:200]
        rec['runtime'] = round(time.time() - t, 3)
        recs.append(rec)
    cols = []
    for r in recs:
        for k in r:
            if k not in cols:
                cols.append(k)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in recs:
            w.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in r.items()})
    os.replace(tmp, out)
    bad = [r['method'] for r in recs if r['status'] != 'ok']
    return (variant, ds['dataset'], n, seed, time.time() - t0, bad)

def summarise():
    rows = []
    for f in sorted(OUT.glob('*/*.csv')):
        with f.open(newline='', encoding='utf-8') as fh:
            rows += list(csv.DictReader(fh))
    if not rows:
        return
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with (Path('output') / 'strong_baselines' / 'strong_baselines_all_runs.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    agg = {}
    for r in rows:
        a = agg.setdefault((r['method'], r['variant']), {'ok': 0, 'bad': 0, 'f1': 0.0, 'shd': 0.0, 'edges': 0.0, 'time': 0.0})
        if r['status'] == 'ok':
            a['ok'] += 1
            a['f1'] += float(r['f1'])
            a['shd'] += float(r['shd'])
            a['edges'] += float(r['n_directed'])
            a['time'] += float(r['runtime'])
        else:
            a['bad'] += 1
    with (Path('output') / 'strong_baselines' / 'strong_baselines_summary.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['method', 'variant', 'runs_ok', 'runs_failed', 'f1', 'shd', 'mean_directed_edges', 'mean_runtime_s'])
        print('\nmethod                     variant        ok  fail     F1     SHD  edges  time(s)')
        for (m, v), a in sorted(agg.items()):
            k = max(a['ok'], 1)
            w.writerow([m, v, a['ok'], a['bad'], round(a['f1'] / k, 4), round(a['shd'] / k, 3), round(a['edges'] / k, 2), round(a['time'] / k, 2)])
            print(f"{m:26s} {v:13s} {a['ok']:4d} {a['bad']:4d}  {a['f1'] / k:.3f}  {a['shd'] / k:6.2f}  {a['edges'] / k:5.1f}  {a['time'] / k:6.2f}")
    print(f"\nWrote {Path('output') / 'strong_baselines' / 'strong_baselines_summary.csv'}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    ap.add_argument('--variants', default='main,lin_laplace,tanh_laplace')
    ap.add_argument('--algorithms', default=','.join(ALGS))
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--allow-missing', action='store_true')
    ap.add_argument('--redo', action='store_true')
    ap.add_argument('--retry-skipped', action='store_true', help='rerun tasks in which any method was skipped or failed')
    o = ap.parse_args()
    algs = [a.strip() for a in o.algorithms.split(',') if a.strip()]
    print('Module check:')
    for mod in ['torch', 'castle', 'dagma', 'lingam', 'sklearn', 'causallearn']:
        print(f"  {mod:12s} {('ok' if importlib.util.find_spec(mod) else 'MISSING')}")
    missing = sorted({a for a in algs for m in NEEDS.get(a, []) if not importlib.util.find_spec(m)})
    if missing:
        print(f'Missing modules for: {missing}')
        print('Install with:  pip install torch gcastle dagma lingam scikit-learn causal-learn')
        if not o.allow_missing:
            print('Stopping. Install the modules above, or pass --allow-missing to record these methods as skipped.')
            return
    with (CODE / 'data' / 'dataset_index.csv').open(newline='', encoding='utf-8-sig') as f:
        index = sorted([r for r in csv.DictReader(f) if r['collection'] == 'llm_causal_order_graphs'], key=lambda r: int(r['nodes']))
    tasks = []
    for variant in o.variants.split(','):
        for ds in index[:2] if o.quick else index:
            for n in [250] if o.quick else [250, 500, 1000, 5000]:
                for seed in [0] if o.quick else [0, 1, 2, 3, 4]:
                    f = OUT / variant / f"{ds['dataset']}__n{n}__seed{seed}.csv"
                    if f.exists() and (not o.redo):
                        if not o.retry_skipped:
                            continue
                        with f.open(newline='', encoding='utf-8') as fh:
                            if all((r['status'] == 'ok' for r in csv.DictReader(fh))):
                                continue
                    tasks.append({'ds': ds, 'n': n, 'seed': seed, 'variant': variant, 'algs': algs})
    tasks.sort(key=lambda t: int(t['ds']['nodes']) * t['n'])
    print(f'{len(tasks)} tasks to run with {o.workers} workers. Output: {OUT}', flush=True)
    import multiprocessing as mp
    t0, done = (time.time(), 0)
    if tasks:
        with mp.Pool(o.workers) as pool:
            for variant, name, n, seed, sec, bad in pool.imap_unordered(run_task, tasks, chunksize=1):
                done += 1
                print(f'[{done}/{len(tasks)}] {variant:12s} {name:28s} n={n:<5d} seed={seed} {sec:7.1f}s  elapsed {(time.time() - t0) / 60:6.1f} min' + (f'  not ok: {bad}' if bad else ''), flush=True)
    summarise()
if __name__ == '__main__':
    if os.environ.get('PYTHONHASHSEED') != '0':
        sys.exit(subprocess.call([sys.executable, str(Path(__file__).resolve())] + sys.argv[1:], env=dict(os.environ, PYTHONHASHSEED='0', OMP_NUM_THREADS='1')))
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass
    main()
