import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = next((p for p in _Path(__file__).resolve().parents if (p / 'src').is_dir()))
_os.chdir(_ROOT)
_sys.path.insert(0, str(_ROOT / 'src'))
for _d in ('tables', 'figures', 'latex', 'tmp'):
    (_ROOT / 'output' / _d).mkdir(parents=True, exist_ok=True)
import pandas as pd, numpy as np
from scipy import stats
rng = np.random.default_rng(1)

def dsci(x, reps=4000):
    x = np.asarray(x)
    b = x[rng.integers(0, len(x), (reps, len(x)))].mean(1)
    return np.percentile(b, [2.5, 97.5])
M = pd.read_csv(_os.path.join(_os.environ.get('ARC_RESULTS', 'results'), 'results_main.csv'), low_memory=False)
M = M[M.variant == 'main']
key = ['dataset', 'n', 'seed', 'base']
P = M.pivot_table(index=key, columns='method', values='f1').reset_index()
P['llm'] = P['hard']
rows = []
C = [('ARC − Data-only', 'arc', 'data'), ('Soft − Data-only', 'soft', 'data'), ('Hard − Data-only', 'hard', 'data'), ('ARC − Soft', 'arc', 'soft'), ('ARC − Hard', 'arc', 'hard'), ('ARC − Conflict-aware', 'arc', 'conflict'), ('RandomOrder − LLMOrder', 'random', 'llm'), ('WrongOrder − LLMOrder', 'wrong', 'llm'), ('OracleOrder − ARC', 'oracle', 'arc')]
for lb, base in [('PC', 'pc_cl'), ('GES', 'ges_cl'), ('HC-BIC', 'hc_bic_lite'), ('All', None)]:
    z = P if base is None else P[P.base == base]
    for name, a, b in C:
        d = z[a] - z[b]
        dd = d.groupby(z.dataset).mean()
        lo, hi = dsci(dd)
        p = stats.wilcoxon(dd).pvalue if (dd != 0).any() else 1.0
        rows.append(dict(learner=lb, contrast=name, delta=d.mean(), ci_lo=lo, ci_hi=hi, wilcoxon_p=p, ds_better=int((dd > 1e-09).sum()), ds_worse=int((dd < -1e-09).sum()), runs_better=int((d > 1e-09).sum()), runs_worse=int((d < -1e-09).sum())))
T = pd.DataFrame(rows)
T.to_csv('output/tables/T9b_paired_tests_full.csv', index=False)
pd.set_option('display.width', 250)
print(T.round(4).to_string())
Cc = pd.read_csv(_os.path.join(_os.environ.get('ARC_RESULTS', 'results'), 'results_corruption.csv'), low_memory=False)
Q = Cc.pivot_table(index=['dataset', 'n', 'seed', 'base', 'rho', 'rep'], columns='method', values='f1').reset_index()
r2 = []
for rho, z in Q.groupby('rho'):
    for name, a, b in [('ARC − fixed rules', 'arc', 'hard_skeleton'), ('ARC − Data-only', 'arc', 'data')]:
        d = z[a] - z[b]
        dd = d.groupby(z.dataset).mean()
        lo, hi = dsci(dd)
        r2.append(dict(rho=rho, contrast=name, delta=d.mean(), ci_lo=lo, ci_hi=hi, wilcoxon_p=stats.wilcoxon(dd).pvalue, ds_better=int((dd > 1e-09).sum()), ds_worse=int((dd < -1e-09).sum())))
R = pd.DataFrame(r2)
R.to_csv('output/tables/T3d_corruption_paired_tests.csv', index=False)
print(R.round(4).to_string())
