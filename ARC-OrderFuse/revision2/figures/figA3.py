import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from style import *
import pandas as pd
OUT = ROOT / 'output' / 'figures'; OUT.mkdir(parents=True, exist_ok=True)
T=pd.read_csv(ROOT / 'revision2' / 'heldout' / 'output' / 'T2_confirmatory.csv').set_index('test')
def p_fmt(p):
    e=int(np.floor(np.log10(p))); m=p/10**e
    return f'${m:.1f}\\times10^{{{e}}}$'
A=[('H1a','H1a','vs data-only learning','GPT prior'),
   ('H1b','H1b','vs order-free control','GPT prior'),
   ('H3a rho=0.75','H3a','vs Soft ($c$ = 0.75)','$\\rho$ = 0.75'),
   ('H3a random','H3a','vs Soft ($c$ = 0.75)','Random order'),
   ('H3a reversed','H3a','vs Soft ($c$ = 0.75)','Reversed order')]
B=[('H2','H2','vs Soft (stated $c$)','GPT prior'),
   ('H3b rho=0.75','H3b','vs order-free control','$\\rho$ = 0.75'),
   ('H3b random','H3b','vs order-free control','Random order'),
   ('H3b reversed','H3b','vs order-free control','Reversed order'),
   ('H4 rho=0','H4','vs Soft ($c$ = 0.75)','$\\rho$ = 0'),
   ('H4 rho=0.15','H4','vs Soft ($c$ = 0.75)','$\\rho$ = 0.15')]
GREEN=('#C9E1A6','#6E9F2C'); PINKBG='#FBE9EF'
fig=plt.figure(figsize=(7.2,5.1))
axA=fig.add_axes([0.37,0.60,0.40,0.31]); axB=fig.add_axes([0.37,0.085,0.40,0.385])
def panel(ax,rows,xlim,ticks,title):
    n=len(rows)
    for i,(key,h,comp,cond) in enumerate(rows):
        y=n-1-i; r=T.loc[key]; m=r.margin
        if i%2==0: ax.axhspan(y-0.5,y+0.5,color='#F4F6FA',zorder=0,lw=0)
        ax.add_patch(plt.Rectangle((xlim[0],y-0.38),m-xlim[0],0.76,color=PINKBG,zorder=0.5,lw=0))
        ax.plot([m,m],[y-0.38,y+0.38],color='#C9466F',lw=1.1,ls=(0,(2,1.5)),zorder=1)
        ax.plot([r.ci_low,r.ci_high],[y,y],color=GREEN[0],lw=5.5,solid_capstyle='round',zorder=2)
        ax.plot([m,r.mean_diff],[y,y],color=GREEN[1],lw=1.0,zorder=3)
        ax.scatter([r.mean_diff],[y],s=46,facecolor='white',edgecolor=GREEN[1],lw=1.8,zorder=4)
        ax.scatter([r.mean_diff],[y],s=10,color=GREEN[1],zorder=5)
        ax.text(r.mean_diff,y+0.30,sgn(r.mean_diff),ha='center',va='bottom',fontsize=7.2,color=INK)
        ax.text(-0.02,y,f'{h}',transform=ax.get_yaxis_transform(),ha='right',va='center',fontsize=8,fontweight='bold',color=INK)
        ax.text(-0.115,y,f'{comp}, {cond}',transform=ax.get_yaxis_transform(),ha='right',va='center',fontsize=7.8,color=INK)
        ax.text(1.04,y,p_fmt(r.p_holm),transform=ax.get_yaxis_transform(),ha='left',va='center',fontsize=7.6)
        ax.text(1.36,y,f'{int(r.nets_above_margin)}/4',transform=ax.get_yaxis_transform(),ha='center',va='center',fontsize=7.8)
    ax.set_ylim(-0.6,n-0.4); ax.set_xlim(*xlim); ax.set_yticks([]); ax.set_xticks(ticks)
    ax.set_xticklabels([sgn(t,2) if t!=0 else '0' for t in ticks],fontsize=7.6)
    for s in ['top','right','left']: ax.spines[s].set_visible(False)
    ax.text(1.04,n-0.25,'Holm $p$',transform=ax.get_yaxis_transform(),ha='left',va='bottom',fontsize=7.8,fontweight='bold')
    ax.text(1.36,n-0.25,'Networks\nabove margin',transform=ax.get_yaxis_transform(),ha='center',va='bottom',fontsize=7.4,fontweight='bold',linespacing=0.95)
    ax.set_xlabel(title,fontsize=8.8,labelpad=4,linespacing=1.7)
    ax.set_ylabel('Hypothesis and comparison',fontsize=8.8)
    ax.yaxis.set_label_coords(-0.86,0.5)
panel(axA,A,(-0.02,0.53),[0,0.1,0.2,0.3,0.4,0.5],'Difference in directed F1, ARC minus comparator\n(a)')
panel(axB,B,(-0.07,0.075),[-0.06,-0.04,-0.02,0,0.02,0.04,0.06],'Difference in directed F1, ARC minus comparator\n(b)')
h=[plt.Line2D([],[],marker='o',ls='',mfc='white',mec=GREEN[1],mew=1.8,ms=6.5,label='Mean difference'),
   plt.Line2D([],[],color=GREEN[0],lw=5.5,label='95% bootstrap interval'),
   plt.Line2D([],[],color='#C9466F',lw=1.1,ls=(0,(2,1.5)),label='Pre-registered margin'),
   plt.Rectangle((0,0),1,1,fc=PINKBG,ec='none',label='Below margin')]
fig.legend(handles=h,loc='upper center',ncol=4,fontsize=7.6,frameon=False,bbox_to_anchor=(0.55,1.0),handlelength=1.6,columnspacing=1.4)
fig.savefig(OUT / 'FigA3_heldout_tests.pdf'); fig.savefig(OUT / 'FigA3_heldout_tests.png', dpi=220)
