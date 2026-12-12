"""Forensic recovery of the double-PPML convention, then a fresh NLLS search.

The original held-out design matrices are absent. The omitted positive origin
is identified by matching the deposited coefficient, not by scoring locations.
This is a compatibility check. The independent estimation is replicate.py.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.spatial.distance import cdist
from scipy.optimize import minimize
try:
    from .gravity import Gravity, fit_free, SCALE, shares
    from .replicate import fetch, OUT, CENTRAL
except ImportError:
    from gravity import Gravity, fit_free, SCALE, shares
    from replicate import fetch, OUT, CENTRAL


def omitted_base_sweep(C,xy,names):
    """The commented POC section in step1.do fits again after 'keep e(included)'.

    The second PPML includes all origin rows but only the retained dummies.
    Pool every all-zero origin with one omitted positive origin. Destination
    effects are profiled out. Check every possible omitted positive origin.
    """
    idx=np.flatnonzero(np.isfinite(xy[:,0]))
    while len(idx):
        keep=C[np.ix_(idx,idx)].sum(0)>0
        if keep.all(): break
        idx=idx[keep]
    counts=C[np.ix_(idx,idx)]
    mask=~np.eye(len(idx),dtype=bool)
    d=cdist(xy[idx]*SCALE,xy[idx]*SCALE)
    feature=-np.log(np.where(mask,d/100,1))
    y=shares(counts)
    active=counts.sum(1)>0
    zero='|'.join(names[k] for k in idx[~active])
    rows=[]
    for ref in np.flatnonzero(active):
        col=active.copy()
        col[ref]=False
        def obj(theta):
            intercept=np.zeros(len(idx))
            intercept[col]=theta[1:]
            v=np.where(mask,theta[0]*feature+intercept[:,None],-np.inf)
            lp=v-logsumexp(v,axis=0)
            r=np.exp(lp)-y
            return -(y[mask]*lp[mask]).sum(), np.r_[(r*feature).sum(),r.sum(1)[col]]
        sol=minimize(obj,np.r_[1.,np.zeros(col.sum())],jac=True,method='BFGS',
                     options={'gtol':1e-9,'maxiter':500})
        assert np.max(abs(sol.jac))<1e-6
        rows.append(dict(omitted=names[idx[ref]],pooled_with=zero,zeta=sol.x[0],
                         pairs=int(mask.sum()),max_gradient=np.max(abs(sol.jac))))
    return rows


def fit(task):
    t,nstarts,seed=task
    C,xy,names=fetch()
    sample=xy.copy()
    sample[t]=np.nan
    old=pd.read_csv(OUT/'joint.csv').set_index('name').loc[names[t]]
    sweep=omitted_base_sweep(C,sample,names)
    sweep=sorted(sweep,key=lambda row:abs(row['zeta']-old.zeta))
    item=sweep[0]
    assert abs(item['zeta']-old.zeta)<1e-6
    assert abs(sweep[1]['zeta']-old.zeta)>1e-6
    g=Gravity(C,sample,~np.isfinite(sample[:,0]),item['zeta'],names.index('Kanes'))
    x,fit_details=fit_free(g,g.starts(nstarts,seed+t),[27,36],[45,42])
    alpha,fitted=g.decoded(x)
    info=dict(name=names[t],central=int(names[t] in CENTRAL),**item,
              archived_zeta=old.zeta,strict_zeta=old.strict_zeta,
              zeta_abs_gap=abs(item['zeta']-old.zeta),
              runner_up_zeta_abs_gap=abs(sweep[1]['zeta']-old.zeta),
              min_possible_zeta=min(r['zeta'] for r in sweep),
              max_possible_zeta=max(r['zeta'] for r in sweep),
              archived_loss=old.loss,loss_gap=fit_details['loss']-old.loss,
              archived_error_km=old.error_km,
              error_km=np.linalg.norm((fitted[t]-xy[t])*SCALE),
              **fit_details)
    return info,[dict(name=names[t],**r) for r in sweep]


def run(starts,workers,seed):
    _,xy,_=fetch()
    tasks=[(int(i),starts,seed) for i in np.flatnonzero(np.isfinite(xy[:,0]))]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results=list(pool.map(fit,tasks))
    frame=pd.DataFrame([r[0] for r in results])
    frame.to_csv(OUT/'historical.csv',index=False,float_format='%.12g')
    sweep=pd.DataFrame([row for r in results for row in r[1]])
    sweep.to_csv(OUT/'historical_sweep.csv',index=False,float_format='%.12g')
    stats=dict(n=len(frame),starts=starts,seed=seed,
               max_absolute_zeta_gap=float(frame.zeta_abs_gap.max()),
               min_runner_up_gap=float(frame.runner_up_zeta_abs_gap.min()),
               median_km=float(frame.error_km.median()),mean_km=float(frame.error_km.mean()),
               median_abs_loss_gap=float(frame.loss_gap.abs().median()),
               within_1e_4_loss=int((frame.loss_gap.abs()<1e-4).sum()),
               lower_by_more_than_1e_4=int((frame.loss_gap< -1e-4).sum()),
               higher_by_more_than_1e_4=int((frame.loss_gap>1e-4).sum()),
               within_1km_error=int(((frame.error_km-frame.archived_error_km).abs()<1).sum()))
    (OUT/'historical.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(stats)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--starts',type=int,default=120)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--seed',type=int,default=20190313)
    args=p.parse_args()
    run(args.starts,args.workers,args.seed)
