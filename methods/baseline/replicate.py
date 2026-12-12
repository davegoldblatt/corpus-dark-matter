"""Run independent strict leave-one-anchor-out fits with hidden elasticity."""
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
try:
    from .gravity import fit_fold,city_size,SCALE
except ImportError:
    from gravity import fit_fold,city_size,SCALE

ROOT=Path(__file__).resolve().parent
INP=ROOT/'inputs'
OUT=ROOT/'results'
CENTRAL=['Hattus','Hanaknak','Kanes','Mamma','Tapaggas','Samuha','Unipsum','Zimishuna','Karahna']

def fetch():
    anchor=pd.read_csv(INP/'anchors.csv').set_index('name')
    C=pd.read_csv(INP/'flows.csv').pivot(index='origin',columns='destination',values='count')
    assert C.shape==(25,25) and len(anchor)==15
    assert C.index.equals(C.columns) and np.isnan(np.diag(C)).all() and C.isna().sum().sum()==25
    names=C.index.to_list()
    C=C.fillna(0).to_numpy(float)
    xy=anchor.reindex(names)[['lon','lat']].to_numpy(float)
    return C,xy,names

def fold(request):
    target,starts,seed,lo,hi=request
    C,xy,names=fetch()
    ref=names.index('Kanes')
    info,a,est,cov=fit_fold(C,xy,target,ref,lo,hi,starts,seed)
    size=city_size(a,est,info['zeta'])
    if target is None:
        # Public artifact includes no new candidate-site pins.
        return dict(name='full',**info,city_sizes=dict(zip(names,size*100/size[ref])))
    n=names[target]
    return dict(name=n,central=int(n in CENTRAL),**info)

def summary(frame):
    return dict(n=len(frame),median_km=float(frame.error_km.median()),mean_km=float(frame.error_km.mean()),
                central_mean_km=float(frame.loc[frame.central==1,'error_km'].mean()),
                central_median_km=float(frame.loc[frame.central==1,'error_km'].median()),
                n_covered=int(frame.covered.sum()),median_area_km2=float(frame.area_km2.median()))

def run(starts,workers,seed,lo,hi):
    C,xy,names=fetch()
    tasks=[(i,starts,seed+int(i),lo,hi) for i in np.flatnonzero(np.isfinite(xy[:,0]))]
    if workers==1:
        rows=list(map(fold,tasks))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows=list(pool.map(fold,tasks))
    frame=pd.DataFrame(rows)
    frame.to_csv(OUT/'refit.csv',index=False,float_format='%.10g')
    meta=dict(seed=seed,starts=starts,lo=lo,hi=hi,**summary(frame),
              rank_deficient=int(frame.rank_deficient.sum()),numerical_warning=int(frame.numerical_warning.sum()),
              score_norm_over_1e_4=int((frame.polish_score_norm>1e-4).sum()),
              under_1m=int((frame.closest_pair_km<.001).sum()))
    (OUT/'refit.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(meta,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--starts',type=int,default=120)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--seed',type=int,default=20190313)
    args=p.parse_args()
    run(args.starts,args.workers,args.seed,[27,36],[45,42])
