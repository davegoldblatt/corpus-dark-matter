"""Exploratory nested empirical radius diagnostic for the trade-weighted centroid.

The reproduction driver runs this after preparing the archive.
No external inputs beyond the prepared count and anchor CSVs are required.
"""
from pathlib import Path
from math import ceil, pi
import json
import numpy as np
import pandas as pd
from baseline.gravity import SCALE
from baseline.replicate import fetch

HERE = Path(__file__).resolve().parent


def predict(w, xy, target, available):
    """Only visible anchors can contribute, even through the fallback."""
    assert target not in available
    weights=w[target,available]
    chosen=xy[available]
    assert np.isfinite(chosen).all()
    return np.average(chosen, axis=0, weights=weights) if weights.sum() else chosen.mean(axis=0)


def train_only(w,xy,target,visible):
    """Never consult hidden coordinates or hidden incident edges in calibration."""
    assert target not in visible
    residual=[]
    isolated=[]
    for t in visible:
        anchors=visible[visible!=t]
        assert target not in anchors and t not in anchors
        pred=predict(w,xy,t,anchors)
        residual.append(float(np.linalg.norm(pred-xy[t])))
        isolated.append(int(w[t,anchors].sum()==0))
    rank=ceil(.90*(len(visible)+1))
    assert rank<=len(visible)
    radius=sorted(residual)[rank-1]
    center=predict(w,xy,target,visible)
    return center,radius,rank,residual,isolated


def check_no_leakage(w,xy,t,visible,original):
    # Extreme false truth, including in the isolation fallback, must have no effect.
    shifted=xy.copy()
    shifted[t]=[1e12,-1e12]
    center,radius,rank,errors,isolated=train_only(w,shifted,t,visible)
    np.testing.assert_array_equal(center,original[0])
    assert (radius,rank,errors,isolated)==original[1:]
    # The query's flows can place the point but cannot choose its radius.
    reduced=w.copy()
    reduced[t,:]=reduced[:,t]=0
    alt=train_only(reduced,shifted,t,visible)
    assert alt[1:]==original[1:]
    np.testing.assert_array_equal(alt[0],xy[visible].mean(0))


def target_summary(w,xy,t,visible):
    center,r,k,res,isolated=train_only(w,xy,t,visible)
    # Positive-area overlap with each coarse longitude band. Do not export center.
    x=center[0]
    left,right=np.array([32.5,34.5])*SCALE[0]
    bands=[bool(x-r<left),bool(x+r>left and x-r<right),bool(x+r>right)]
    return dict(n_visible=len(visible),rank=k,radius_km=r,area_km2=pi*r*r,
                median_residual_km=float(np.median(res)),anchors_inside=int((np.linalg.norm(
                    xy[visible]-center,axis=1)<=r).sum()),
                bands_intersected=[label for label,b in zip(['west','central','east'],bands) if b],
                isolation_fallbacks=sum(isolated))


def main():
    C,coords,names=fetch()
    xy=coords*SCALE
    known=np.flatnonzero(np.isfinite(xy).all(axis=1))
    assert len(known)==15
    w=C+C.T
    rows=[]
    inner=[]
    for t in known:
        visible=known[known!=t]
        masked=xy.copy()
        masked[t]=np.nan
        result=train_only(w,masked,t,visible)
        check_no_leakage(w,masked,t,visible,result)
        center,r,k,res,isolated=result
        assert k==14
        # Use the concealed coordinate only to score the already-fixed circle.
        error=float(np.linalg.norm(xy[t]-center))
        rows.append(dict(name=names[t],error_km=error,rank=k,radius_km=r,area_km2=pi*r*r,
                         hit=int(error<=r),isolation_fallbacks=sum(isolated)))
        for i,e,iso in zip(visible,res,isolated):
            inner.append(dict(outer=names[t],inner=names[i],error_km=e,isolated=iso))
    df=pd.DataFrame(rows)
    assert len(inner)==210 and len(df)==15
    cross=HERE.parent/'analysis'/'neighbors.csv'
    if cross.exists():
        ref=pd.read_csv(cross).set_index('name')
        np.testing.assert_allclose(df.error_km,ref.loc[df.name,'weighted_km'],rtol=0,atol=1e-6)
    case=names.index('Purushaddum')
    u=names.index('Ulama')
    all15=target_summary(w,xy,case,known)
    omit=target_summary(w,xy,case,known[known!=u])
    assert all15['rank']==15 and np.isclose(all15['radius_km'],df.error_km.max())
    stats=dict(outer_folds=len(df),inner_residuals=len(inner),hits=int(df.hit.sum()),
               misses=df.loc[df.hit==0,'name'].tolist(),median_radius_km=float(df.radius_km.median()),
               min_radius_km=float(df.radius_km.min()),max_radius_km=float(df.radius_km.max()),
               median_area_km2=float(df.area_km2.median()),mean_area_km2=float(df.area_km2.mean()),
               median_error_km=float(df.error_km.median()),isolated_inner=int(df.isolation_fallbacks.sum()),
               target_all=all15,target_without_ulama=omit,
               validation='all 15 outer-coordinate substitutions and flow deletions passed',
               limitation='Exploratory sensitivity, no conformal coverage guarantee')
    df.to_csv(HERE/'calibration_folds.csv',index=False,float_format='%.10g')
    pd.DataFrame(inner).to_csv(HERE/'calibration_inner.csv',index=False,float_format='%.10g')
    (HERE/'calibration.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(json.dumps(stats,indent=2))


if __name__=='__main__':
    main()
