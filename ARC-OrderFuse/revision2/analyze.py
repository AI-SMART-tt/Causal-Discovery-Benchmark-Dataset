import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]
_OUT = _ROOT / 'output' / 'revision2'; _OUT.mkdir(parents=True, exist_ok=True); _os.chdir(_OUT)
_sys.path.insert(0, str(_ROOT / 'src'))
import pandas as pd, numpy as np
from scipy.stats import wilcoxon
pd.set_option('display.width',250)
d=pd.read_csv('main.csv', low_memory=False); d['rho']=d['rho'].astype(str)
data=d[d.method=='data'][['dataset','n','seed','base','f1']].rename(columns={'f1':'f1_data'})
x=d[d.method!='data'].merge(data,on=['dataset','n','seed','base'])
x['delta']=x.f1-x.f1_data
bo=x[x.method=='boot_only'][['dataset','n','seed','base','prior','rho','rep','f1']].rename(columns={'f1':'f1_boot'})
x=x.merge(bo,on=['dataset','n','seed','base','prior','rho','rep'],how='left')
x['dboot']=x.f1-x.f1_boot
order=['0.0','0.15','0.3','0.5','0.75','1.0','rev']
c=x[x.prior=='corrupt']
c.to_pickle('c.pkl'); x.to_pickle('x.pkl')
print('legacy check (should be fixed 0.75 -> .429/.000 ; c=.55 conflict .587/.510):')
print(c[c.method.str.startswith('legacy')].groupby(['method','rho']).f1.mean().unstack().loc[:,order].round(3))
M=['arc','boot_only','legacy_soft_c0.75','legacy_conflict_c0.55','softboot_c0.75','fixedw_0.8','fixedw_0.55','arc_guard1.645']
def risk(g):
    q=g.delta.quantile(0.1)
    return pd.Series({'F1':g.f1.mean(),'below_data':(g.delta<-1e-9).mean(),'mean_loss_if_below':-g.delta[g.delta<-1e-9].mean() if (g.delta<-1e-9).any() else 0,'CVaR10':g.delta[g.delta<=q].mean(),'below_boot':(g.dboot<-1e-9).mean()})
r=c[c.method.isin(M)].groupby(['rho','method']).apply(risk)
print(r.round(3).to_string())
