import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from style import *
import pandas as pd
OUT = ROOT / 'output' / 'figures'; OUT.mkdir(parents=True, exist_ok=True)
D=pd.read_csv(ROOT / 'output' / 'revision2' / 'calib_rows.csv.gz'); D=D[D.src=='hc'].copy()
D['bin']=np.minimum((D.a*5).astype(int),4); D['m']=np.minimum(0.98,(1+D.a)/2)
S=[('LG_tanhG','LLM-Graphs, tanh + Gaussian'),('tanh_laplace','LLM-Graphs, tanh + Laplace'),('lin_laplace','LLM-Graphs, linear + Laplace'),('BN','BNLearn, discrete')]
acc=np.array([[D[(D.setting==k)&(D.bin==b)].ok.mean() for b in range(5)] for k,_ in S])
mp=np.array([[D[(D.setting==k)&(D.bin==b)].m.mean() for b in range(5)] for k,_ in S])
ns=[250,500,1000,5000,10000]
top=np.full((4,5),np.nan); cnt=np.zeros((4,5))
for i,(k,_) in enumerate(S):
    for j,n in enumerate(ns):
        q=D[(D.setting==k)&(D.bin==4)&(D.n==n)]
        if len(q): top[i,j]=q.ok.mean(); cnt[i,j]=len(q)
fig=plt.figure(figsize=(7.1,2.75))
a1=fig.add_axes([0.235,0.25,0.34,0.52]); a2=fig.add_axes([0.595,0.25,0.29,0.52])
norm=Normalize(0.55,1.0)
heat(a1,acc,[l for _,l in S],['0–0.2','0.2–0.4','0.4–0.6','0.6–0.8','0.8–1.0'],SEQ_G,norm,fmt=lambda v,i,j:f'{v:.3f}',fs=7.6)
mm=mp.mean(0)
for j in range(5):
    a1.add_patch(plt.Rectangle((j+0.04,-0.66),0.92,0.46,color='#EFEFEF',clip_on=False,lw=0))
    a1.text(j+0.5,-0.43,f'{mm[j]:.2f}',ha='center',va='center',fontsize=7.4)
a1.text(-0.12,-0.43,'Anchor value, Eq. (12)',ha='right',va='center',fontsize=7.6,color=INK2)
a1.set_xlabel('HC-BIC vote stability $|x^{\\mathrm{HC}}|$\n(a)',fontsize=8.8,labelpad=4,linespacing=1.7)
a1.set_ylabel('Data-generating setting',fontsize=8.8,labelpad=6)
heat(a2,top,['']*4,[str(n) for n in ns],SEQ_G,norm,fmt=lambda v,i,j:f'{v:.3f}'+('$^{\\dagger}$' if cnt[i,j]<30 else ''),fs=7.6)
a2.set_yticks([]); a2.set_xlabel('Sample size $n$\n(b)',fontsize=8.8,labelpad=4,linespacing=1.7)
cbar(fig,[0.905,0.29,0.013,0.44],SEQ_G,norm,'Accuracy',ticks=[0.6,0.7,0.8,0.9,1.0])
fig.savefig(OUT / 'FigA2_anchor_calibration.pdf'); fig.savefig(OUT / 'FigA2_anchor_calibration.png', dpi=300)
print(np.round(acc,3)); print(np.round(mp,3))
