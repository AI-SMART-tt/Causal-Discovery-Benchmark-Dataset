import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = next((p for p in _Path(__file__).resolve().parents if (p / 'src').is_dir()))
_os.chdir(_ROOT)
_sys.path.insert(0, str(_ROOT / 'src'))
for _d in ('tables', 'figures', 'latex', 'tmp'):
    (_ROOT / 'output' / _d).mkdir(parents=True, exist_ok=True)
import numpy as np
import pandas as pd

def block_ci(g, rng, reps=4000):
    d = g.groupby('dataset').f1.mean().to_numpy()
    b = d[rng.integers(0, len(d), (reps, len(d)))].mean(1)
    return np.percentile(b, [2.5, 97.5])
S = pd.read_csv('results/strong_baselines/strong_baselines_all_runs.csv')
S = S[(S.status == 'ok') & ~S.method.str.endswith('_std')]
rng = np.random.default_rng(0)
rows = []
for (v, m), g in S.groupby(['variant', 'method']):
    lo, hi = block_ci(g, rng)
    rows.append(dict(variant=v, method=m, runs=len(g), f1=g.f1.mean(), f1_sd=g.f1.std(), ci_lo=lo, ci_hi=hi, shd=g.shd.mean(), precision=g.precision.mean(), recall=g.recall.mean(), skeleton_f1=g.skeleton_f1.mean(), orient_f1=g.orient_f1.mean(), runtime=g.runtime.mean()))
pd.DataFrame(rows).to_csv('output/tables/T21d_strong_baselines_three_settings_final.csv', index=False)
M = pd.read_csv(_os.path.join(_os.environ.get('ARC_RESULTS', 'results'), 'results_main.csv'), low_memory=False)
M = M[(M.collection == 'llm_causal_order_graphs') & M.method.isin(['data', 'arc', 'hard', 'soft', 'oracle'])]
rng = np.random.default_rng(0)
rows = []
for (v, m), g in M.groupby(['variant', 'method']):
    lo, hi = block_ci(g, rng)
    rows.append(dict(variant=v, method=m, f1=g.f1.mean(), ci_lo=lo, ci_hi=hi, shd=g.shd.mean(), skel=g.skeleton_f1.mean(), orient=g.orient_f1.mean(), runs=len(g)))
pd.DataFrame(rows).to_csv('output/tables/T21e_order_guided_three_settings.csv', index=False)
print(pd.DataFrame(rows).round(3).to_string())
