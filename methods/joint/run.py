"""Joint grid search invoked by reproduce.py in models and all modes."""
from pathlib import Path
from time import perf_counter
import argparse
import json
import resource
import sys
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from .model import initialize, Kernel, solve, configure, SCALE
from .travel import topology,cache
from baseline.gravity import profile_ppml
from baseline.replicate import fetch

HERE=Path(__file__).resolve().parent


def prediction(C,sample,ref,target,cells,area,metrics,native,stress=False):
    z,_=profile_ppml(C,sample,np.isfinite(sample).all(axis=1))
    starts=initialize(C,sample,cells,target)
    if stress:
        rng=np.random.default_rng(20261213+int(target))
        free=np.flatnonzero(~np.isfinite(sample).all(axis=1))
        for _,orders in starts:
            orders.extend(rng.permutation(free) for j in range(36))
    outputs=[]
    for arm,d in metrics:
        kernel=Kernel(cells,z,d)
        point,region,mass,diag,details=solve(C,ref,kernel,starts,native,target,area,iterations=2000 if stress else 250)
        kernel.rows.cache_clear()
        diag.update(arm=arm,zeta=z)
        outputs.append((point,region,mass,diag,details))
    return outputs


def run(archive,stress=False):
    result=HERE/"stability" if stress else HERE
    result.mkdir(exist_ok=True)
    start=perf_counter()
    native=configure()
    costs=np.load(cache(archive),mmap_mode='r')
    G,xy,areas,mask,_=topology(archive)
    cells=xy[mask]
    area=areas[mask]
    assert costs.shape==(len(cells),len(cells))
    metrics=[('A',None),('B',costs)]
    nearest=cKDTree(xy*SCALE)
    eligible=cKDTree(cells*SCALE)
    index=np.full(len(xy),-1)
    index[mask]=np.arange(len(cells))
    C,observed,names=fetch()
    ref=names.index('Kanes')
    held=np.flatnonzero(np.isfinite(observed).all(axis=1))
    diagnostics=[]
    rows=[]
    cases=[]
    tasks=[(names[t],int(t),[int(t)]) for t in held]
    case=names.index('Purushaddum')
    tasks.extend([('target_all',case,[]),('target_no_Ulama',case,[names.index('Ulama')])])
    for label,target,hide in tasks:
        t0=perf_counter()
        sample=observed.copy()
        sample[hide]=np.nan
        assert np.isnan(sample[target]).all()
        pred=prediction(C,sample,ref,target,cells,area,metrics,native,stress)
        for point,region,mass,diag,details in pred:
            diagnostics.extend(dict(fold=label,arm=diag['arm'],**s) for s in details)
            if label.startswith('target_'):
                w,c,e=np.bincount(np.digitize(cells[:,0],[32.5,34.5]),weights=mass,minlength=3)
                cases.append(dict(case=label,west=w,central=c,east=e,**diag))
                continue
            truth=observed[target]
            full=index[nearest.query(truth*SCALE)[1]]
            snap=eligible.query(truth*SCALE)[1]
            error=float(np.linalg.norm((cells[point]-truth)*SCALE))
            rows.append(dict(fold=label,error_km=error,covered=int(full>=0 and region[full]),
                         covered_snap=int(region[snap]),truth_eligible=int(full>=0),**diag))
        print('completed',label,'seconds',round(perf_counter()-t0,2),flush=True)
        pd.DataFrame(rows).to_csv(result/'folds.csv',index=False,float_format='%.10g')
        pd.DataFrame(diagnostics).to_csv(result/'starts.csv',index=False,float_format='%.10g')
    pd.DataFrame(cases).to_csv(result/'case_bands.csv',index=False,float_format='%.10g')
    df=pd.DataFrame(rows)
    a,b=[df.loc[df.arm==arm].set_index('fold') for arm in ['A','B']]
    assert len(a)==len(b)==15 and a.index.equals(b.index)
    assert np.array_equal(a.zeta,b.zeta)
    improve=a.error_km-b.error_km
    paired=pd.DataFrame({'A_error_km':a.error_km,'B_error_km':b.error_km,'A_minus_B_km':improve,
                         'A_covered':a.covered,'B_covered':b.covered,
                         'A_area_km2':a.area_km2,'B_area_km2':b.area_km2})
    paired.to_csv(result/'paired.csv',float_format='%.10g')
    def summary(tab):
        return dict(median_km=float(tab.error_km.median()),mean_km=float(tab.error_km.mean()),
                    covered=int(tab.covered.sum()),covered_snap=int(tab.covered_snap.sum()),
                    median_area_km2=float(tab.area_km2.median()),
                    median_max_start_spread_km=float(tab.max_start_spread_km.median()),
                    converged_best=int(tab.converged.sum()),converged_starts=int(tab.converged_starts.sum()),
                    alpha_warnings=int(tab.alpha_warnings.sum()),
                    max_remaining_improvement=float(tab.conditional_improvement.max()))
    ok=bool(improve.median()>=10 and (improve>0).sum()>=12 and b.covered.sum()>=max(12,a.covered.sum())
            and b.area_km2.median()<=a.area_km2.median())
    scale=2**20 if sys.platform=='darwin' else 1024
    meta=dict(A=summary(a),B=summary(b),median_paired_gain_km=float(improve.median()),
              B_wins=int((improve>0).sum()),ties=int((improve==0).sum()),passes_gate=ok,
              eligible_truths=int(a.truth_eligible.sum()),elapsed_seconds=perf_counter()-start,
              peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/scale,
              n_cells=len(cells),unknowns_per_fold=11,shares=600,starts=6,maximum_sweeps=48 if stress else 12)
    (result/'summary.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(meta,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('archive',type=Path)
    p.add_argument('--stress',action='store_true')
    args=p.parse_args()
    run(args.archive,args.stress)
