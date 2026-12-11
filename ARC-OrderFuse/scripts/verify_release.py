import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd

def compare(a_path, b_path, tol):
    a = pd.read_csv(a_path, low_memory=False); b = pd.read_csv(b_path, low_memory=False)
    if list(a.columns) != list(b.columns):
        return 'DIFF', f'columns differ: only recomputed {sorted(set(a.columns) - set(b.columns))}, only released {sorted(set(b.columns) - set(a.columns))}'
    if len(a) != len(b):
        return 'DIFF', f'row count {len(a)} vs {len(b)}'
    num = [c for c in a.columns if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c])]
    key = [c for c in a.columns if c not in num]

    def ordered(df):
        k = pd.DataFrame({c: df[c].fillna('').astype(str) for c in key})
        for c in num: k[c] = df[c].round(9)
        return df.loc[k.sort_values(key + num, kind='mergesort', na_position='first').index].reset_index(drop=True)
    a, b = ordered(a), ordered(b)
    for c in key:
        if not (a[c].fillna('').astype(str).values == b[c].fillna('').astype(str).values).all():
            return 'DIFF', f'text column {c} differs'
    worst, wcol = 0.0, ''
    for c in num:
        x = a[c].to_numpy(float); y = b[c].to_numpy(float)
        if not np.array_equal(np.isnan(x), np.isnan(y)):
            return 'DIFF', f'missing values differ in {c}'
        d = np.nanmax(np.abs(x - y)) if np.isfinite(x).any() else 0.0
        if d > worst: worst, wcol = d, c
    if worst <= tol:
        return ('SAME' if worst == 0 else 'TOL'), (f'max |diff| {worst:.2e} in {wcol}' if worst else f'{len(a)} rows identical')
    return 'DIFF', f'max |diff| {worst:.3g} in {wcol}'

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('recomputed', nargs='?', default='output'); ap.add_argument('released', nargs='?', default='results')
    ap.add_argument('--tol', type=float, default=1e-9)
    args = ap.parse_args()
    new, old = Path(args.recomputed), Path(args.released)
    pairs = [(new / 'results' / f.name, f) for f in sorted(old.glob('results_*.csv'))]
    pairs += [(new / 'tables' / f.relative_to(old / 'tables'), f) for f in sorted((old / 'tables').rglob('*.csv'))]
    counts = {'SAME': 0, 'TOL': 0, 'DIFF': 0, 'MISSING': 0}
    for a, b in pairs:
        if not a.exists():
            status, msg = 'MISSING', 'not recomputed'
        else:
            try:
                status, msg = compare(a, b, args.tol)
            except Exception as exc:
                status, msg = 'DIFF', f'error: {exc}'
        counts[status] += 1
        print(f'{status:8s} {b.relative_to(old)}  {msg}')
    print(f"\n{len(pairs)} released files: {counts['SAME']} identical, {counts['TOL']} within {args.tol:g}, {counts['DIFF']} different, {counts['MISSING']} not recomputed")
    sys.exit(0 if counts['DIFF'] == 0 and counts['MISSING'] == 0 else 1)

if __name__ == '__main__':
    main()
