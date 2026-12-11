import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]
_OUT = _ROOT / 'output' / 'revision2'; _OUT.mkdir(parents=True, exist_ok=True); _os.chdir(_OUT)
_sys.path.insert(0, str(_ROOT / 'src'))
import pandas as pd, numpy as np
from scipy.stats import wilcoxon
pd.set_option('display.width',250); pd.set_option('display.max_columns',40)
d=pd.read_csv('r4.csv',low_memory=False)
data=d[d.method=='data'][['dataset','n','seed','base','f1']].rename(columns={'f1':'f1_data'})
x=d[d.method!='data'].merge(data,on=['dataset','n','seed','base'])
x['lvl']=np.where(x.setting=='gpt','GPT',np.where(x.setting.str.startswith('rho_'),x.setting.str.replace(r'rho_(.*)_r\d','\\1',regex=True),x.setting))
x.to_pickle('r4.pkl')
L=['GPT','0.0','0.15','0.3','0.5','0.75','1.0','rev']
g=x[x.lvl.isin(L)]
t=g.groupby(['method','lvl']).f1.mean().unstack()[L]
print('== A. data-side controls =='); print(t.loc[['arc','boot_only','boot_upd','boot_hc','boot_pc','fixedw_0.8','soft']].round(3).to_string())
print('== B. hyperparameters =='); hp=[m for m in t.index if m.startswith('hp_')]
tb=t.loc[['arc']+hp].copy()
best=t.loc[['boot_only']].max()
tb['min_over_levels_vs_boot(1.0,rev)']=tb[['1.0','rev']].min(axis=1)-t.loc['boot_only','1.0']
print(tb.round(3).to_string())
