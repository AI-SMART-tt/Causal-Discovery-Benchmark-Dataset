import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from style import *
import pandas as pd
OUT = ROOT / 'output' / 'figures'; OUT.mkdir(parents=True, exist_ok=True)
d=pd.read_csv(ROOT / 'output' / 'revision2' / 'r5.csv')
t=d.pivot_table(index='method',columns='lvl',values='f1',aggfunc='mean')
A=[0.5,0.55,0.6,0.65,0.7,0.75,0.8,0.85,0.9,0.95]; fam=[f'fixedL_{a:g}' for a in A]
lv=['GPT','0.0','0.15','0.3','0.5','0.75','1.0','rev']; cols=['GPT','$\\rho$ = 0','0.15','0.30','0.50','0.75','Random','Reversed']
best=t.loc[fam,lv].max(); reg=(best-t[lv])
rows=fam+['arc_a0.8_k4']; R=reg.loc[rows].values
labs=[f'Fixed $a_{{\\mathrm{{L}}}}$ = {a:.2f}' for a in A]+['ARC']
fig=plt.figure(figsize=(7.1,7.2))
ax=fig.add_axes([0.20,0.565,0.63,0.415])
norm=Normalize(0,0.55)
heat(ax,R,labs,cols,SEQ_P,norm,fmt=lambda v,i,j:f'{v:.3f}',fs=7.4,gap=1.6)
ax.axhline(10,color='white',lw=4)
ax.get_yticklabels()[-1].set_color(HIL); ax.get_yticklabels()[-1].set_fontweight('bold')
ax.set_xlabel('Order prior (GPT) or corruption of the supplied order\n(a)',fontsize=8.8,labelpad=4,linespacing=1.7)
ax.set_ylabel('Fusion rule',fontsize=8.8,labelpad=6)
cbar(fig,[0.86,0.615,0.014,0.30],SEQ_P,norm,'Regret',ticks=[0,0.1,0.2,0.3,0.4,0.5])
mx=reg.loc[rows].max(axis=1).values; mn=reg.loc[rows].mean(axis=1).values
blues=LinearSegmentedColormap.from_list('b',['#C9D5EE','#3E5FA8'])
colr=[blues(k/9) for k in range(10)]+[HIL]
names=[f'{a:.2f}' for a in A]+['ARC']
o=[10]+list(range(10)); names=[names[i] for i in o]; colr=[colr[i] for i in o]; mx=mx[o]; mn=mn[o]
for k,(vals,title,tk,pos,cap) in enumerate([(mx,'Largest\nregret',[0.2,0.4],[0.04,0.06,0.42,0.39],'(b)'),
                                           (mn,'Mean\nregret',[0.05,0.10],[0.54,0.06,0.42,0.39],'(c)')]):
    a=fig.add_axes(pos,projection='polar')
    radial(a,vals,names,colr,highlight=0,rmax=max(vals),center=title,ticks=tk)
    fig.text(pos[0]+pos[2]/2,0.0,cap,ha='center',fontsize=8.8)
fig.savefig(OUT / 'FigA1_fixed_weight_family.pdf'); fig.savefig(OUT / 'FigA1_fixed_weight_family.png', dpi=300)
print(np.round(mx,3),np.round(mn,3))
