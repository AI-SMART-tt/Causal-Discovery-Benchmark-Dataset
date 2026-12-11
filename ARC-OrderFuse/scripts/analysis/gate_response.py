import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = next((p for p in _Path(__file__).resolve().parents if (p / 'src').is_dir()))
_os.chdir(_ROOT)
_sys.path.insert(0, str(_ROOT / 'src'))
for _d in ('tables', 'figures', 'latex', 'tmp'):
    (_ROOT / 'output' / _d).mkdir(parents=True, exist_ok=True)
import numpy as np
import pandas as pd
C = pd.read_csv(_os.path.join(_os.environ.get('ARC_RESULTS', 'results'), 'results_corruption.csv'), low_memory=False)
C['rho'] = C.rho.astype(str)
a = C[C.method == 'arc'].copy()
nodes = pd.read_csv('data/dataset_index.csv', encoding='utf-8-sig').set_index('dataset').nodes
a['size'] = np.where(a.dataset.map(nodes) >= 20, 'large', 'small')
cols = ['prior_edge_acc', 'rel_llm', 'rel_pc', 'conflicts', 'llm_wins', 'data_wins', 'abstain', 'f1']
T = a.groupby(['size', 'rho'])[cols].mean().reset_index()
T.to_csv('output/tables/T3b_gate_response_to_corruption.csv', index=False)
print(T.round(3).to_string())
