import sys, json, time, random, multiprocessing as mp
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_grid as R
ARGS = {'alpha': 0.05, 'max_cond': 2, 'max_parents': 3, 'max_iter': 100}
OUT = ROOT / 'revision2' / 'splitruns'

def counts_for(base, headers, rows, dtype, seeds):
    import baseline as B
    counts, done = {}, 0
    for s in seeds:
        _, brows = B.bootstrap_rows(headers, rows, len(rows), s)
        d, u = R.run_base(base, headers, brows, dtype, ARGS)
        if base == 'hc_bic_lite': d, u = R.dag_to_cpdag(headers, d)
        done += 1
        for a, b in d:
            k = tuple(sorted((a, b))); counts.setdefault('||'.join(k), [0, 0, 0])[0 if (a, b) == k else 1] += 1
        for p in u: counts.setdefault('||'.join(sorted(p)), [0, 0, 0])[2] += 1
    return {'reps': done, 'counts': counts}

def task(t):
    import baseline as B
    ds, n, seed, variant = t
    out = OUT / variant / f"{ds['dataset']}__n{n}__seed{seed}.json"
    if out.exists(): return str(out), 0
    t0 = time.time()
    headers, rows, dtype = R.load_data(ds, n, seed, variant)
    rec = {'dataset': ds['dataset'], 'n': n, 'seed': seed, 'variant': variant, 'boot': {}}

    rec['boot']['pc_indep'] = counts_for('pc_cl', headers, rows, dtype, [B.stable_int('arc_boot_pc_indep', variant, ds['dataset'], n, seed, r) for r in range(20)])

    rng = random.Random(B.stable_int('split', variant, ds['dataset'], n, seed)); idx = list(range(len(rows))); rng.shuffle(idx)
    h1 = [rows[i] for i in idx[:len(rows)//2]]; h2 = [rows[i] for i in idx[len(rows)//2:]]
    rec['boot']['pc_split'] = counts_for('pc_cl', headers, h1, dtype, [B.stable_int('arc_boot_split_pc', variant, ds['dataset'], n, seed, r) for r in range(20)])
    rec['boot']['hc_split'] = counts_for('hc_bic_lite', headers, h2, dtype, [B.stable_int('arc_boot_split_hc', variant, ds['dataset'], n, seed, r) for r in range(20)])
    rec['time'] = round(time.time() - t0, 1)
    out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(rec))
    return str(out), rec['time']

def main(which, workers=4):
    import baseline as B
    import csv
    with (ROOT / 'data' / 'dataset_index.csv').open(encoding='utf-8-sig') as f: idx = list(csv.DictReader(f))
    tasks = []
    for ds in idx:
        if which == 'lg' and ds['collection'] == 'bnlearn': continue
        if which == 'bn' and (ds['collection'] != 'bnlearn' or ds['dataset'] == 'mildew'): continue
        sizes = R.BN_SIZES if ds['collection'] == 'bnlearn' else R.LG_SIZES
        for n in sizes:
            if which == 'test' and not (ds['dataset'] == 'asia' and n == 1000): continue
            for seed in R.SEEDS:
                if which == 'test' and seed > 0: continue
                tasks.append((ds, n, seed, 'main'))
    tasks.sort(key=lambda t: -t[1])
    print(len(tasks), 'tasks', flush=True)
    with mp.Pool(workers) as pool:
        for i, (p, tt) in enumerate(pool.imap_unordered(task, tasks)):
            if i % 20 == 0: print(i, p, tt, flush=True)

if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4)
