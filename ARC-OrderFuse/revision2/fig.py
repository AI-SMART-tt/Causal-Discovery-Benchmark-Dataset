import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]
_OUT = _ROOT / 'output' / 'revision2'; _OUT.mkdir(parents=True, exist_ok=True); _os.chdir(_OUT)
_sys.path.insert(0, str(_ROOT / 'src'))
import pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
c=pd.read_pickle('c.pkl'); t=c.groupby(['rho','method']).f1.mean().unstack()
fam=[f'fixedw_{a:g}' for a in [0.55,0.6,0.65,0.7,0.75,0.8,0.85,0.9,0.95]]
fig,ax=plt.subplots(1,2,figsize=(10,4.2))
for k,(lvl,lab) in enumerate([('1.0','random order'),('rev','reversed order')]):
    a=ax[k]
    a.plot(t.loc['0.0',fam],t.loc[lvl,fam],'o-',color='0.5',label='fixed log-odds weight, same evidence (a_L=0.55…0.95)')
    for m,mk,col,lb in [('boot_only','s','tab:green','bootstrap votes, no order'),('legacy_soft_c0.75','v','tab:red','Hard/Soft/Conflict, c=0.75'),('legacy_conflict_c0.55','^','tab:orange','fixed rules, c=0.55'),('softboot_c0.75','x','tab:purple','Soft with bootstrap evidence, c=0.75'),('arc','*','tab:blue','ARC')]:
        a.scatter(t.loc['0.0',m],t.loc[lvl,m],marker=mk,s=140 if m=='arc' else 60,color=col,label=lb,zorder=3)
    a.axhline(0.530,ls=':',color='k',lw=0.8); a.text(0.6,0.535,'data only',fontsize=8)
    a.set_xlabel('Directed F1, correct order (ρ=0)'); a.set_ylabel(f'Directed F1, {lab}'); a.grid(alpha=.3)
ax[0].legend(fontsize=7,loc='lower left')
plt.tight_layout(); plt.savefig('fig_R2_tradeoff.png',dpi=160)
