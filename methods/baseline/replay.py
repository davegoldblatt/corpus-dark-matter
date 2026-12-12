"""Recompute the QJE objective, PPML, archive LOO errors and coverage diagnostics.

Only read CSV. Never run the Python 2, Stata, R or shell scripts in the deposit.
"""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
try:
    from .prepare import SUB, OUT
    from .replicate import fetch, CENTRAL, summary
    from .gravity import SCALE, profile_ppml, shares, evaluate_ellipse, city_size
except ImportError:
    from prepare import SUB, OUT
    from replicate import fetch, CENTRAL, summary
    from gravity import SCALE, profile_ppml, shares, evaluate_ellipse, city_size


def archive_cov(path,code,estimate,truth):
    idx=[code+'_lng',code+'_lat']
    V=pd.read_csv(path,index_col=0).loc[idx,idx].to_numpy()
    asym=np.max(abs(V-V.T))/max(1.,np.max(abs(V)))
    V=(V+V.T)/2
    eig=np.linalg.eigvalsh(V)
    checks=dict(relative_asymmetry=asym,smallest_eigenvalue=eig[0],largest_eigenvalue=eig[-1])
    if not np.isfinite(eig).all() or eig[0]<=0:
        return dict(error_km=np.linalg.norm((estimate-truth)*SCALE),
                    area_km2=np.nan,covered=np.nan,mahal_sq=np.nan,
                    quality='indefinite',**checks)
    status='ill_conditioned' if eig[-1]/eig[0]>1e8 else 'positive_definite'
    return dict(**evaluate_ellipse(estimate,truth,V),quality=status,**checks)


def eq8(C,coords,alpha,zeta):
    D=cdist(coords*SCALE,coords*SCALE)
    np.fill_diagonal(D,np.inf)
    p=shares(alpha[:,None]*(D**-zeta))
    return dict(loss=float(np.sum((p-shares(C))**2)),
                negative_alpha=int((alpha<0).sum()),
                negative_share=int((p<0).sum()),above_one_share=int((p>1).sum()),
                closest_pair_km=D.min())


def first_stage(main,C,xy,codes):
    z,inf=profile_ppml(C,xy,np.isfinite(xy[:,0]))
    d=main/'step1'
    raw=pd.read_csv(d/'step1_processed.csv')
    old=pd.read_csv(d/'step1_data.csv')
    b=np.loadtxt(d/'coefs.csv')
    assert abs(z+b[0])<1e-6
    i=np.array([codes.index(k) for k in raw.id_i])
    j=np.array([codes.index(k) for k in raw.id_j])
    np.testing.assert_array_equal(C[i,j],raw.N_ij.values)
    np.testing.assert_allclose(np.linalg.norm((xy[i]-xy[j])*SCALE,axis=1),raw.distances,atol=1e-7)
    X=old.iloc[:,3:].to_numpy()
    mu=np.exp(X@b)
    u=old.s_ij.to_numpy()-mu
    slope_influence=u*(X@np.linalg.inv((X.T*mu)@X)[0])
    n2=len(C)*(len(C)-1)
    se_legacy=np.sqrt((slope_influence@slope_influence)*len(X)/n2)
    first=pd.DataFrame({'code':old.id_i,'obs':old.s_ij,'pred':mu}).groupby('code').sum()
    first.to_csv(OUT/'stage1_origin_totals.csv',float_format='%.10g')
    return dict(zeta_fit=float(z),zeta_archive=float(-b[0]),n_step1=len(X),
                n_step2=n2,archive_design_score_log_distance=float(X[:,0]@u),
                step1_exported_stata_se=float(np.sqrt(np.loadtxt(d/'var.csv',delimiter=',')[0,0])),
                profiled_hc0_se=float(np.linalg.norm(inf)),archive_rebuilt_se=float(se_legacy),
                archive_se=float(np.sqrt(np.loadtxt(main/'cov_twostep.csv',delimiter=',')[0,0])))


def replay(source):
    C,xy,names=fetch()
    base=source/SUB
    main=base/'main'
    cities=pd.read_csv(main/'cities.csv').set_index('city_name').reindex(names)
    codes=cities.id.to_list()
    report=pd.read_csv(main/'report_table_twostepse.csv').set_index('name').reindex(names)
    coords=report[['varphi_est','lambda_est']].to_numpy()
    known=np.isfinite(xy[:,0])
    np.testing.assert_allclose(xy[known],coords[known],atol=1e-7)
    z=float(pd.read_csv(main/'zeta.csv').zeta.iloc[0])
    # Read full precision outputs from cities.csv and coordinates.csv.
    coords[known]=xy[known]
    lost=pd.read_csv(main/'coordinates.csv').set_index('city_name').reindex(names)
    coords[~known]=lost[['longitude','latitude']].to_numpy()[~known]
    a=cities.alpha.to_numpy()
    scores=eq8(C,coords,a,z)
    sizes=city_size(a,coords,z)
    np.testing.assert_allclose(sizes,cities['size'],rtol=5e-7)
    objective=float(np.loadtxt(main/'obj_val.csv'))
    assert abs(scores['loss']-objective)<1e-7
    opt=pd.read_csv(main/'appended.csv',usecols=['status','obj_val'])
    audit=dict(step1=first_stage(main,C,xy,codes),step2=dict(**scores,
        archived_loss=objective,archive_starts=len(opt),
        archive_status_zero=int((opt.status==0).sum()),
        archive_within_1e_5=int((opt.obj_val-objective<1e-5).sum()),
        max_size_delta=float(np.max(np.abs(sizes-cities['size'].to_numpy())))))
    for tag,sub in [('single','poc2'),('joint','poc')]:
        rows=[]
        for t in np.flatnonzero(known):
            code=codes[t]
            path=base/'for_maps'/sub/(code if tag=='single' else code+'Unknown')
            val=pd.read_csv(path/'optimum.csv',header=None,index_col=0).iloc[:,0]
            fitted=xy.copy()
            for k in np.r_[np.flatnonzero(~known),t]:
                fitted[k]=val.loc[[codes[k]+'_lng',codes[k]+'_lat']].to_numpy()
            estimated_alpha=val.loc[[c+'_a' for c in codes]].to_numpy()
            max_change=np.linalg.norm((fitted[~known]-coords[~known])*SCALE,axis=1).max()
            if tag=='single': assert max_change<1e-6 and val.zeta==z
            ellipse=archive_cov(path/'cov_twostep.csv',code,fitted[t],xy[t])
            anchor_free=known.copy()
            anchor_free[t]=False
            zeta_fresh,_=profile_ppml(C,xy,anchor_free)
            lon_region=val['pu01_lng']
            region='west' if lon_region<32.5 else 'middle' if lon_region<34.5 else 'east'
            rows.append(dict(name=names[t],central=int(names[t] in CENTRAL),**ellipse,
                             purushaddum_band=region,
                             zeta=val.zeta,strict_zeta=zeta_fresh,max_lost_shift_km=max_change,
                             **eq8(C,fitted,estimated_alpha,val.zeta)))
        df=pd.DataFrame(rows)
        df.to_csv(OUT/(tag+'.csv'),index=False,float_format='%.12g')
        n_ok=df.covered.notna().sum()
        m=summary(df)
        audit[tag]=dict(**m,definite_covariances=int(n_ok),
                        invalid_covariances=df.loc[df.covered.isna(),'name'].to_list(),
                        ill_conditioned=df.loc[df.quality=='ill_conditioned','name'].to_list(),
                        negative_effect_folds=int((df.negative_alpha>0).sum()),
                        lower_hits=m['n_covered'],upper_hits=m['n_covered']+len(df)-int(n_ok))
    (OUT/'archive.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps(audit,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    replay(p.parse_args().source)
