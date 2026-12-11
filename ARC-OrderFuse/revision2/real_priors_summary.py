from pathlib import Path
import pandas as pd
from scipy.stats import spearmanr
ROOT = Path(__file__).resolve().parents[1]
s = pd.read_csv(ROOT / 'output' / 'revision2' / 'S3_real_priors_dataset_level.csv')
print(f'{len(s)} combinations of {s.prior.nunique()} priors and {s.dataset.nunique()} datasets')
for m in ['arc', 'hard_skeleton', 'soft']:
    print(f'{m:14s} below data-only in {(s[m] < s.data).sum()} of {len(s)}')
r = spearmanr(s.acc, s.arc - s.soft)
print(f'Spearman(prior edge accuracy, ARC - soft) = {r.statistic:.2f}, p = {r.pvalue:.2g}')
