import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = next((p for p in _Path(__file__).resolve().parents if (p / 'src').is_dir()))
_os.chdir(_ROOT)
_sys.path.insert(0, str(_ROOT / 'src'))
for _d in ('tables', 'figures', 'latex', 'tmp'):
    (_ROOT / 'output' / _d).mkdir(parents=True, exist_ok=True)
import sys, numpy as np, pandas as pd
from scipy import stats
E, T = (sys.argv[1], sys.argv[2])
M = pd.read_csv(f'{E}/results_main.csv', low_memory=False)
m = M[M.variant == 'main']
BASE = {'pc_cl': 'PC', 'ges_cl': 'GES', 'hc_bic_lite': 'HC-BIC'}
LAB = {'data': '', 'hard': '+Hard', 'soft': '+Soft', 'conflict': '+Conflict', 'arc': '+ARC', 'oracle': '+Oracle'}
d = m[m.method.isin(LAB)].copy()
d['alg'] = d.base.map(BASE) + d.method.map(LAB)
piv = d.pivot_table(index='dataset', columns='alg', values='f1')
ranks = piv.rank(axis=1, ascending=False)
k, N = (piv.shape[1], piv.shape[0])
chi, p = stats.friedmanchisquare(*[piv[c] for c in piv.columns])
q = stats.studentized_range.ppf(0.95, k, 1000000.0) / np.sqrt(2)
cd = q * np.sqrt(k * (k + 1) / (6.0 * N)) if q else float('nan')
rng = np.random.default_rng(7)
idx = rng.integers(0, N, size=(2000, N))
R = ranks.to_numpy()
bs = R[idx].mean(1)
out = pd.DataFrame({'algorithm': piv.columns, 'mean_f1': piv.mean().values, 'mean_rank': ranks.mean().values, 'rank_lo': np.percentile(bs, 2.5, axis=0), 'rank_hi': np.percentile(bs, 97.5, axis=0)}).sort_values('mean_rank')
out['friedman_chi2'] = chi
out['friedman_p'] = p
out['nemenyi_cd'] = cd
out['k'] = k
out['N'] = N
out.to_csv(f'{T}/T20_rank_diagnostic.csv', index=False)
print(out.round(3).to_string())
print(k, N, round(chi, 2), p, round(cd, 3))
