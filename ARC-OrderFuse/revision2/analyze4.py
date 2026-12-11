import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]
_OUT = _ROOT / 'output' / 'revision2'; _OUT.mkdir(parents=True, exist_ok=True); _os.chdir(_OUT)
_sys.path.insert(0, str(_ROOT / 'src'))
import pandas as pd, numpy as np
pd.set_option('display.width',250)
d=pd.read_csv('corr.csv',low_memory=False); d['rho']=d.rho.astype(str)
d['setting']=np.where(d.variant=='main', np.where(d.collection=='bnlearn','BNLearn','LLMG tanh+Gauss'), d.variant.map({'tanh_laplace':'LLMG tanh+Laplace','lin_laplace':'LLMG lin+Laplace'}))
data=d[d.method=='data'][['variant','dataset','n','seed','base','f1']].rename(columns={'f1':'f1_data'})
x=d[d.method!='data'].merge(data,on=['variant','dataset','n','seed','base'])
x.to_pickle('corr.pkl')
order=['','0.0','0.5','1.0','rev']
f0=x[x.flip==0]
f0=f0.assign(lvl=np.where(f0.prior=='gpt','GPT',f0.rho))
t=f0.groupby(['setting','method','lvl']).f1.mean().unstack('lvl')[['GPT','0.0','0.15','0.3','0.5','0.75','1.0','rev']]
print(t.round(3).to_string())
print('data-only by setting', x.groupby('setting').f1_data.mean().round(3).to_dict())
