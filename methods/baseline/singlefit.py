"""Conditional reproduction. Full-sample lost positions, alpha starts and zeta.

Test signed versus positive effects on the same fixed-location problem. No
held-out location starts or fold optima, but full-sample estimates carry
information from those coordinates. Never use these as blind scores.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.spatial.distance import cdist
try:
    from .prepare import SUB,OUT
    from .replicate import fetch,CENTRAL
    from .gravity import shares,SCALE
    from .conditioning import signed_jac
except ImportError:
    from prepare import SUB,OUT
    from replicate import fetch,CENTRAL
    from gravity import shares,SCALE
    from conditioning import signed_jac


def fit(request):
    source,t,seed,nstarts=request
    C,xy,names=fetch()
    truth=xy[t].copy()
    unknown=~np.isfinite(xy[:,0])
    main=source/SUB/'main'
    init=pd.read_csv(main/'cities.csv').set_index('city_name').reindex(names)
    lost=pd.read_csv(main/'coordinates.csv').set_index('city_name').reindex(names)
    xy[unknown]=lost[['longitude','latitude']].to_numpy()[unknown]
    xy[t]=np.nan
    z=float(pd.read_csv(main/'zeta.csv').zeta.iloc[0])
    a0=init.alpha.to_numpy()
    fixed=names.index('Kanes')
    free=np.array([t])
    which=np.delete(np.arange(len(names)),fixed)
    y=shares(C)
    scale=np.maximum(a0[which],.01)
    rng=np.random.default_rng(seed+t)
    strength=C[t]+C[:,t]
    partners=strength>0
    mean=np.average(xy[partners],axis=0,weights=strength[partners])
    starts=[(mean,1.)]
    # Extra starts for narrow local minima when the target nearly coincides
    # with a partner and its exporter propensity tends toward zero.
    for radius,multiplier in [(.05,1.),(.00005,1e-4),(.003,.01)]:
        for pt in xy[partners]:
            starts.append((pt+rng.normal(size=2)*radius,multiplier))
    while len(starts)<nstarts:
        if len(starts)%2:
            starts.append((rng.uniform(np.nanmin(xy,axis=0),np.nanmax(xy,axis=0)),1.))
        else:
            starts.append((mean+rng.normal(size=2)*.6,1.))
    def decode(v):
        pts=xy.copy()
        pts[t]=v[:2]
        alpha=a0.copy()
        alpha[which]=v[2:]*scale
        return pts,alpha
    def residual(v):
        pts,a=decode(v)
        D=cdist(pts*SCALE,pts*SCALE)
        D[np.diag_indices(len(pts))]=np.inf
        w=np.maximum(D,1e-8)**(-z)*a[:,None]
        return (w/w.sum(0)-y).ravel()
    def jac(v):
        pts,a=decode(v)
        _,J=signed_jac(pts,a,z,free,fixed)
        J[:,2:]*=scale
        return J
    result=dict(name=names[t],central=int(names[t] in CENTRAL))
    for label,low in [('positive',0.),('signed',-np.inf)]:
        solutions=[]
        lo=np.r_[27.,36.,low/scale]
        hi=np.r_[45.,42.,np.inf/scale]
        for start,multiplier in starts[:nstarts]:
            v=np.r_[start,a0[which]/scale]
            v[2:][which==t]*=multiplier
            s=least_squares(residual,np.clip(v,lo,hi),jac=jac,bounds=(lo,hi),
                            x_scale='jac',ftol=1e-12,xtol=1e-12,gtol=1e-10,max_nfev=450)
            solutions.append(s)
        best=min(solutions,key=lambda s:s.cost)
        pts,a=decode(best.x)
        assert max(abs(a))<1e20
        result.update({label+'_loss':2*best.cost,
                       label+'_error_km':np.linalg.norm((pts[t]-truth)*SCALE),
                       label+'_negative_alpha':int((a<0).sum()),
                       label+'_converged':sum(s.success for s in solutions),
                       label+'_near_best':sum(2*(s.cost-best.cost)<1e-6 for s in solutions),
                       label+'_best_norm':best.optimality})
    return result


def run(source,seed,workers,nstarts):
    _,xy,_=fetch()
    tasks=[(source,int(i),seed,nstarts) for i in np.flatnonzero(np.isfinite(xy[:,0]))]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows=list(pool.map(fit,tasks))
    frame=pd.DataFrame(rows).set_index('name')
    archived=pd.read_csv(OUT/'single.csv').set_index('name')
    frame['archived_error_km']=archived.error_km
    frame['archived_loss']=archived.loss
    frame.to_csv(OUT/'singlefit.csv',float_format='%.12g')
    stats=dict(n=len(frame),starts=nstarts,seed=seed)
    for label in ['signed','positive']:
        loss_gap=frame[label+'_loss']-archived.loss
        err=frame[label+'_error_km']
        stats[label]=dict(median_km=float(err.median()),mean_km=float(err.mean()),
                          central_mean_km=float(err[frame.central==1].mean()),
                          median_abs_loss_gap=float(loss_gap.abs().median()),
                          within_1e_4_loss=int((loss_gap.abs()<1e-4).sum()),
                          lower_by_more_than_1e_4=int((loss_gap< -1e-4).sum()),
                          higher_by_more_than_1e_4=int((loss_gap>1e-4).sum()),
                          within_1km_error=int(((err-archived.error_km).abs()<1).sum()),
                          folds_with_negative_effect=int((frame[label+'_negative_alpha']>0).sum()))
    (OUT/'singlefit.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(stats)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('--starts',type=int,default=48)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--seed',type=int,default=20190313)
    args=p.parse_args()
    run(args.source,args.seed,args.workers,args.starts)
