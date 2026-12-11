import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]
_OUT = _ROOT / 'output' / 'revision2'; _OUT.mkdir(parents=True, exist_ok=True); _os.chdir(_OUT)
_sys.path.insert(0, str(_ROOT / 'src'))
import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
v=pd.read_csv('votes.csv')
v['setting']=np.where(v.variant=='main', np.where(v.collection=='bnlearn','BNLearn (discrete)','LLM-Graphs, tanh + Gaussian'), v.variant.map({'tanh_laplace':'LLM-Graphs, tanh + Laplace','lin_laplace':'LLM-Graphs, linear + Laplace'}))
fig,ax=plt.subplots(1,3,figsize=(14,4.2))
bins=[0,0.2,0.4,0.6,0.8,1.0001]; mids=[0.1,0.3,0.5,0.7,0.9]
for s,g in v[v.x_hc!=0].groupby('setting'):
    acc=g.groupby(pd.cut(g.x_hc.abs(),bins,include_lowest=True),observed=False).apply(lambda q:(q.x_hc>0).mean())
    ax[0].plot(mids,acc.values,'o-',label=s)
ax[0].plot([0,1],[0.5,1],'k:',lw=0.8,label='anchor mapping (1+|x|)/2')
ax[0].set_xlabel('HC-BIC vote stability |x|'); ax[0].set_ylabel('Direction accuracy on true adjacencies'); ax[0].legend(fontsize=7); ax[0].set_title('(a) Anchor calibration'); ax[0].grid(alpha=.3)
x=pd.read_pickle('corr.pkl')
s=x[(x.variant=='main')&(x.rep==0)&(x.method.isin(['arc','boot_only','fixedw_0.8','arc_no_anchor']))]
s=s.assign(lvl=np.where(s.prior=='gpt','GPT',s.rho))
lab={'arc':'ARC','boot_only':'bootstrap votes, no order','fixedw_0.8':'fixed weight a_L=0.8','arc_no_anchor':'ARC, HC reliability estimated'}
topacc={0.0:0.969,0.1:0.875,0.2:0.782,0.3:0.688,0.4:0.594}
for k,(lvl,tt) in enumerate([('GPT','(b) GPT order prior'),('rev','(c) Reversed order')]):
    a=ax[k+1]
    for m,gg in s[s.lvl==lvl].groupby('method'):
        r=gg.groupby('flip').f1.mean(); a.plot([topacc[f] for f in r.index],r.values,'o-',label=lab[m])
    a.invert_xaxis(); a.set_xlabel('Accuracy of the strongest anchor votes (|x|≥0.8) after flipping'); a.set_ylabel('Directed F1'); a.set_title(tt); a.grid(alpha=.3); a.axhline(0.530,ls=':',color='k',lw=0.8)
ax[1].legend(fontsize=7)
plt.tight_layout(); plt.savefig('fig_R2-3_anchor.png',dpi=150)
