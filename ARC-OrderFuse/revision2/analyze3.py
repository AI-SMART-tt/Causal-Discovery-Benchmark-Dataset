import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]
_OUT = _ROOT / 'output' / 'revision2'; _OUT.mkdir(parents=True, exist_ok=True); _os.chdir(_OUT)
_sys.path.insert(0, str(_ROOT / 'src'))
import pandas as pd, numpy as np
pd.set_option('display.width',250)
v=pd.read_csv('votes.csv')
v['setting']=np.where(v.variant=='main', np.where(v.collection=='bnlearn','BNLearn (discrete)','LLM-Graphs tanh+Gauss'), v.variant.map({'tanh_laplace':'LLM-Graphs tanh+Laplace','lin_laplace':'LLM-Graphs linear+Laplace'}))
def calib(g, src='x_hc'):
    nz=g[g[src]!=0]; a=nz[src].abs()
    bins=pd.cut(a,[0,0.2,0.4,0.6,0.8,1.0],include_lowest=True)
    return nz.groupby(bins,observed=False).apply(lambda s: (s[src]>0).mean())
print('== HC vote accuracy by |x| bin and setting ==')
print(v.groupby('setting').apply(calib).round(3).to_string())
print('== PC ==')
print(v.groupby('setting').apply(lambda g: calib(g,'x_pc')).round(3).to_string())
print('== HC top-bin (|x|>=0.8) accuracy by setting x n ==')
t=v[v.x_hc.abs()>=0.8].groupby(['setting','n']).apply(lambda s: pd.Series({'acc':(s.x_hc>0).mean(),'share_of_edges':len(s)})).unstack('n')
print(t.round(3).to_string())

print(v[v.x_hc!=0].groupby('setting').apply(lambda s: pd.Series({'HC acc':(s.x_hc>0).mean(),'HC acc weighted':(np.sign(s.x_hc)*s.x_hc.abs()).sum()/s.x_hc.abs().sum()*0.5+0.5})).round(3))

s=v[(v.x_hc.abs()>=0.6)]
e=s.groupby(['setting','dataset','n','edge']).apply(lambda g: pd.Series({'k':len(g),'wrong':(g.x_hc<0).mean()})).reset_index()
e=e[e.k>=3]
print('== per-edge share of strong HC votes that are wrong, across seeds (edges with >=3 strong votes) ==')
print(e.groupby('setting').wrong.apply(lambda w: pd.Series({'edges':len(w),'always right':(w==0).mean(),'mixed':((w>0)&(w<1)).mean(),'always wrong':(w==1).mean()})).unstack().round(3))
