import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]
_OUT = _ROOT / 'output' / 'revision2'; _OUT.mkdir(parents=True, exist_ok=True); _os.chdir(_OUT)
_sys.path.insert(0, str(_ROOT / 'src'))
import pandas as pd, numpy as np, json, sys
from pathlib import Path

import arcfuse as A
pd.set_option('display.width',250)
d=pd.read_csv('decor_split.csv',low_memory=False); d['rho']=d.rho.astype(str)
d=d[d.has_split==1]
data=d[d.method=='data'][['dataset','n','seed','base','f1']].rename(columns={'f1':'f1_data'})
x=d[d.method!='data'].merge(data,on=['dataset','n','seed','base'])
x['lvl']=x.prior.where(x.prior=='gpt',x.rho); x['fam']=np.where(x.collection=='bnlearn','BNLearn','LLM-Graphs')
print('configs with split:', d[['dataset','n','seed']].drop_duplicates().shape[0])
t=x.groupby(['fam','boots','method','lvl']).f1.mean().unstack('lvl')[['gpt','0.0','0.5','1.0','rev']]
print(t.round(3).to_string())
print(x.groupby(['boots','method','lvl']).f1.mean().unstack('lvl')[['gpt','0.0','0.5','1.0','rev']].round(3).to_string())
print('data-only', x.groupby('fam').f1_data.mean().round(3).to_dict())

rows=[]
for f in (_ROOT / 'revision2' / 'splitruns' / 'main').glob('*.json'):
    s=json.loads(f.read_text()); c=json.loads((_ROOT / 'runs' / 'main' / f.name).read_text())
    import csv
    coll=c['collection']; ds=c['dataset']
    te=[tuple(r) for r in csv.reader(open(str(_ROOT / 'data' / coll / ds / 'edges.csv')))][1:]
    for a,b in te:
        if a not in c['nodes'] or b not in c['nodes']: continue
        pair=tuple(sorted((a,b))); sg=1 if pair==(a,b) else -1
        for name,(bp,bh) in {'shared':(c['boot']['pc_cl'],c['boot']['hc_bic_lite']),'indep_idx':(s['boot']['pc_indep'],c['boot']['hc_bic_lite']),'split':(s['boot']['pc_split'],s['boot']['hc_split'])}.items():
            rows.append(dict(fam='BNLearn' if coll=='bnlearn' else 'LLM-Graphs',ds=ds,n=c['n'],seed=c['seed'],boots=name,xpc=A.boot_vote(bp,pair)*sg,xhc=A.boot_vote(bh,pair)*sg))
v=pd.DataFrame(rows)
def dep(g):
    g=g[(g.xpc!=0)&(g.xhc!=0)]; wa=g.xpc<0; wb=g.xhc<0
    return pd.Series({'pairs':len(g),'PC err':wa.mean(),'HC err':wb.mean(),'P(PC wrong|HC wrong)':wa[wb].mean(),'P(PC wrong|HC right)':wa[~wb].mean(),'phi':np.corrcoef(wa,wb)[0,1]})
print(v.groupby(['fam','boots']).apply(dep).round(3).to_string())
