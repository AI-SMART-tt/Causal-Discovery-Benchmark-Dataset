import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]
_OUT = _ROOT / 'output' / 'revision2'; _OUT.mkdir(parents=True, exist_ok=True); _os.chdir(_OUT)
_sys.path.insert(0, str(_ROOT / 'src'))
import pandas as pd, numpy as np
from scipy.stats import wilcoxon
pd.set_option('display.width',250)
c=pd.read_pickle('c.pkl'); x=pd.read_pickle('x.pkl')
order=['0.0','0.15','0.3','0.5','0.75','1.0','rev']
acc=c[c.method=='arc'].groupby('rho').prior_edge_acc.mean()
print('edge acc', acc.loc[order].round(3).to_dict())

t=c.groupby(['rho','method']).f1.mean().unstack()
dec=pd.DataFrame({'data':0.530,'boot':t['boot_only'],'arc':t['arc'],'fixed075':t['legacy_soft_c0.75'],'fixed055':t['legacy_conflict_c0.55']}).loc[order]
dec['data_side']=dec.boot-dec.data
dec['arc_vs_boot']=dec.arc-dec.boot
dec['fixed_vs_boot']=dec.fixed075-dec.boot
dec['suppressed_%']=np.where(dec.fixed_vs_boot<0,100*(1-dec.arc_vs_boot/dec.fixed_vs_boot),np.nan)
print(dec.round(3).to_string())

def dl(meth, ref, rho, sub=None):
    g=c[(c.rho==rho)]
    if sub is not None: g=g[sub(g)]
    a=g[g.method==meth].groupby('dataset').f1.mean(); b=g[g.method==ref].groupby('dataset').f1.mean()
    dd=(a-b).dropna()
    p=wilcoxon(dd).pvalue if (dd!=0).any() else 1
    return f'{dd.mean():+.3f} ({(dd>0).sum()}/{len(dd)} better, p={p:.3g})'
for rho in order:
    print('ARC vs boot', rho, dl('arc','boot_only',rho), '| ARC vs data', dl('arc','legacy_soft_c0.75',rho) if False else '')

fam=['boot_only']+[f'fixedw_{a:g}' for a in [0.55,0.6,0.65,0.7,0.75,0.8,0.85,0.9,0.95]]
best=t[fam].max(axis=1)
cand=fam+['arc','fixedL_estPC','softboot_c0.55','softboot_c0.75','legacy_soft_c0.75','legacy_conflict_c0.55','arc_guard1.645','arc_a0L_0.5']
reg=pd.DataFrame({m:(best-t[m]) for m in cand}).loc[order]
out=pd.DataFrame({'max_regret':reg.max(),'mean_regret':reg.mean(),'F1_rho0':t.loc['0.0',cand],'F1_random':t.loc['1.0',cand],'F1_rev':t.loc['rev',cand]})
print(out.sort_values('max_regret').round(3).to_string())

c['size']=np.where(c.p<20,'<20','>=20')
print(c[c.method.isin(['arc','boot_only','legacy_conflict_c0.55','arc_guard1.645'])].groupby(['size','rho','method']).f1.mean().unstack().loc[(slice(None),['0.5','1.0','rev']),:].round(3).to_string())
print(c[c.method=='data'].groupby('size').f1.mean() if 'data' in c.method.unique() else c.groupby('size').f1_data.mean().round(3))

r=c[c.rho=='1.0']; a=r[r.method=='arc'].set_index(['dataset','n','seed','base','rep']); b=r[r.method=='boot_only'].set_index(['dataset','n','seed','base','rep'])
below=a.delta<-1e-9
print('random: ARC below data', below.mean().round(3), '; of these, boot-only also below', (b.loc[below[below].index].delta<-1e-9).mean().round(3))
