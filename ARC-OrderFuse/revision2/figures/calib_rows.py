import os, sys, json, glob, collections
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]; os.chdir(ROOT); sys.path.insert(0,str(ROOT/'src'))
import numpy as np, pandas as pd
import baseline as B, arcfuse as A, prior as P
PRI=Path('priors/blind'); rows=[]
for var in ['main','tanh_laplace','lin_laplace']:
    for f in sorted(glob.glob(f'runs/{var}/*.json')):
        r=json.load(open(f)); nodes=r['nodes']; coll,ds=r['collection'],r['dataset']
        true={(a,b) for a,b in B.read_edges(Path('data')/coll/ds/'edges.csv')}
        prior=P.consensus_prior(nodes,P.load_orders(PRI,coll,ds,'gpt-5.4-mini','blind_full'))
        d0={tuple(e) for e in r['base']['pc_cl']['directed']}; u0={frozenset(e) for e in r['base']['pc_cl']['undirected']}
        votes=A.build_votes(A.skeleton_pairs(d0,u0),prior,r['boot']['pc_cl'],r['boot']['hc_bic_lite'])
        setting = ('BN' if coll=='bnlearn' else 'LG_tanhG') if var=='main' else var
        for (a,b),v in votes.items():
            if (a,b) not in true and (b,a) not in true: continue
            for src in ('hc','pc'):
                x=v[src]
                if x==0: continue
                rows.append(dict(setting=setting,src=src,n=r.get('n',r.get('sample_size')),ds=ds,seed=r.get('seed'),
                                 a=abs(x),ok=int((x>0)==((a,b) in true))))
D=pd.DataFrame(rows); Path('output/revision2').mkdir(parents=True,exist_ok=True); D.to_csv('output/revision2/calib_rows.csv.gz',index=False)
D['bin']=np.minimum((D.a*5).astype(int),4)
h=D[D.src=='hc']
print(h.groupby(['setting','bin']).ok.mean().unstack().round(3))
print(h.groupby(['setting','bin']).size().unstack())
print(h.assign(m=np.minimum(0.98,(1+h.a)/2)).groupby(['setting','bin']).m.mean().unstack().round(3))
print(h[h.bin==4].groupby(['setting','n']).ok.agg(['mean','size']).round(3).unstack(0))
p=D[D.src=='pc']; print('PC'); print(p.groupby(['setting','bin']).ok.mean().unstack().round(3))
