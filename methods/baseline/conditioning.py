"""Numerical stress checks on the archived optimum and covariance exports."""
from pathlib import Path
from decimal import Decimal, localcontext
import argparse
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import chi2
try:
    from .prepare import SUB,OUT
    from .gravity import shares,SCALE
    from .replicate import fetch
except ImportError:
    from prepare import SUB,OUT
    from gravity import shares,SCALE
    from replicate import fetch


def signed_jac(xy,alpha,zeta,free,ref):
    """Direct distances in degrees internally rescaled to kilometers.

    The signed linear effects here allow a diagnostic of negative estimates.
    Jacobian columns are raw free longitudes, latitudes, then exporter effects.
    """
    d2=cdist(xy*SCALE,xy*SCALE,'sqeuclidean')
    np.fill_diagonal(d2,np.inf)
    w=d2**(-zeta/2)
    assigned=w*alpha[:,None]
    total=assigned.sum(axis=0)
    n=len(xy)
    na=len(free)
    J=np.zeros((2*na+n-1,n,n))
    for k in [0,1]:
        diff=xy[:,k,None]-xy[None,:,k]
        tangent=-zeta*SCALE[k]**2*diff/d2
        for l,t in enumerate(free):
            J[k*na+l,t,:]=assigned[t]*tangent[t]
            J[k*na+l,:,t]=-assigned[:,t]*tangent[:,t]
    for l,t in enumerate(np.delete(np.arange(n),ref)):
        J[2*na+l,t,:]=w[t]
    p=assigned/total
    J=(J-J.sum(1)[:,None,:]*p)/total
    return p,J.reshape(J.shape[0],-1).T


def check(source):
    C,xy,names=fetch()
    base=source/SUB
    codes=pd.read_csv(base/'main/cities.csv').set_index('city_name').reindex(names).id.to_list()
    held=np.flatnonzero(np.isfinite(xy[:,0]))
    rows=[]
    for tag,sub in [('single','poc2'),('joint','poc')]:
        replay=pd.read_csv(OUT/(tag+'.csv')).set_index('name')
        for t in held:
            code=codes[t]
            path=base/'for_maps'/sub/(code if tag=='single' else code+'Unknown')
            v=pd.read_csv(path/'optimum.csv',index_col=0,header=None).iloc[:,0]
            alpha=v.loc[[k+'_a' for k in codes]].to_numpy()
            zeta=v.zeta
            qidx=[code+'_lng',code+'_lat']
            literal=pd.read_csv(path/'cov_twostep.csv',index_col=0,dtype=str).loc[qidx,qidx]
            block=literal.astype(float).to_numpy()
            with localcontext() as ctx:
                ctx.prec=80
                a,b,c,d=map(Decimal,literal.values.ravel())
                det=a*d-((b+c)/2)**2
                exact_area=np.pi*chi2.ppf(.9,2)*SCALE.prod()*float(det.sqrt()) if det>0 else np.nan
                exact_indefinite=det<=0
            sym=(block+block.T)/2
            free=np.r_[np.flatnonzero(~np.isfinite(xy[:,0])),t]
            y=xy.copy()
            for k in free:
                y[k]=v.loc[[codes[k]+'_lng',codes[k]+'_lat']].values
            p,J=signed_jac(y,alpha,zeta,free,codes.index('ka01'))
            # Independent ellipses via degree-space eigendecomposition, no matrix inversion.
            vals,U=np.linalg.eigh(sym)
            delta=y[t]-xy[t]
            q=chi2.ppf(.9,2)
            fit=replay.loc[names[t]]
            assert (min(vals)<=0)==exact_indefinite
            if min(vals)>0:
                semi=np.sqrt(q*vals)
                area=np.pi*semi.prod()*SCALE.prod()
                contains=(((U.T@delta)/semi)**2).sum()<=1
                assert contains==bool(fit.covered)
                np.testing.assert_allclose(area,fit.area_km2,rtol=2e-4)
                np.testing.assert_allclose(exact_area,fit.area_km2,rtol=2e-4)
            else:
                assert pd.isna(fit.covered)
            eps=np.finfo(float).eps
            cond=float(np.linalg.cond(J))
            distances=np.linalg.norm((y-y[t])*SCALE,axis=1)
            distances[t]=np.inf
            ratio=sym[0,1]/np.sqrt(sym[0,0]*sym[1,1])
            E=p-shares(C)
            np.testing.assert_allclose(float(np.sum(E*E)),fit.loss,rtol=1e-8)
            rows.append(dict(fold=tag,name=names[t],nearest_distance_km=distances.min(),
                             determinant_exact_deg4=str(det),area_high_precision_km2=exact_area,
                             corr_symmetrized=ratio,offdiag_1=block[0,1],offdiag_2=block[1,0],
                             condition_J=cond,condition_J_squared_times_epsilon=cond*cond*eps,
                             kappa_trigger=int(cond*cond*eps>1),
                             negative_alpha_names='|'.join(names[k] for k in np.flatnonzero(alpha<0))))
    df=pd.DataFrame(rows)
    df.to_csv(OUT/'conditioning.csv',index=False,float_format='%.15g')
    print(df[df.corr_symmetrized.abs()>1].to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    check(p.parse_args().source)
