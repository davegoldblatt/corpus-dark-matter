"""Check the archived two-stage uncertainty conventions against the raw design."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
try:
    from .prepare import SUB,OUT
    from .gravity import Gravity, UNIT, SCALE, profile_ppml, location_cov, CUT90
    from .replicate import fetch
except ImportError:
    from prepare import SUB,OUT
    from gravity import Gravity, UNIT, SCALE, profile_ppml, location_cov, CUT90
    from replicate import fetch

def calculate(source):
    C,xy,names=fetch()
    main=source/SUB/'main'
    cities=pd.read_csv(main/'cities.csv').set_index('city_name').reindex(names)
    codes=cities.id.to_list()
    full=pd.read_csv(main/'coordinates.csv').set_index('city_name').reindex(names)
    est=full[['longitude','latitude']].values
    lost=~np.isfinite(xy[:,0])
    raw=pd.read_csv(main/'step1/step1_data.csv')
    b=np.loadtxt(main/'step1/coefs.csv')
    X=raw.iloc[:,3:].to_numpy()
    mu=np.exp(X@b)
    u=raw.s_ij.to_numpy()-mu
    slope=u*(X@np.linalg.inv((X.T*mu)@X)[0])
    inf=np.zeros_like(C)
    inf[[codes.index(c) for c in raw.id_i],[codes.index(c) for c in raw.id_j]]=slope
    z=-b[0]
    g=Gravity(C,xy,lost,z,names.index('Kanes'))
    x=np.r_[np.log(cities.alpha.values[g.params]/100),((est[g.free]-[35,39])*UNIT).ravel()]
    J=g.jac(x)
    B=np.linalg.pinv(J,rcond=1e-12)
    # In twostep_var.py, numerical_grad replaces the distance exponent directly
    # with the signed first-stage log-distance coefficient (negative).
    def score(exponent):
        other=Gravity(C,xy,lost,exponent,names.index('Kanes'))
        return other.loss_grad(x)[1]/2
    h=1e-5
    response=(B@B.T)@((score(-z+h)-score(-z-h))/(2*h))
    E=B*g.residual(x)
    cross=np.outer(response,E@inf.ravel())
    legacy=E@E.T+np.outer(response,response)*(slope@slope)*len(raw)/600+cross+cross.T
    # Sensitivity: fully profiled first stage, same 600-row embedding for both
    # estimators and sign-corrected mixed derivative at the fitted elasticity.
    _,fresh=profile_ppml(C,xy,~lost)
    direct=(B@B.T)@((score(z+h)-score(z-h))/(2*h))
    U=E+np.outer(direct,fresh.ravel())
    revised=U@U.T
    # Two intermediate diagnostics isolate the signed derivative and scaling.
    exact_cross=np.outer(-direct,E@inf.ravel())
    correct_sign=E@E.T+np.outer(direct,direct)*(slope@slope)*len(X)/600+exact_cross+exact_cross.T
    U_legacy=E-np.outer(direct,inf.ravel())
    rescaled=U_legacy@U_legacy.T
    legacy_ref=pd.read_csv(main.parent/'for_maps/main/cov_twostep.csv',index_col=0)
    rows=[]
    for i in g.free:
        selector=[codes[i]+'_lng',codes[i]+'_lat']
        V=legacy_ref.loc[selector,selector].values
        V=(V+V.T)/2
        out=dict(name=names[i])
        for tag,V0 in [('archived',V),('reconstructed',location_cov(g,legacy,i)),('correct_sign',location_cov(g,correct_sign,i)),('rescaled',location_cov(g,rescaled,i)),('alternative',location_cov(g,revised,i))]:
            out[tag+'_se_lon'],out[tag+'_se_lat']=np.sqrt(np.diag(V0))
            out[tag+'_corr']=V0[0,1]/np.sqrt(V0[0,0]*V0[1,1])
            out[tag+'_area_km2']=(np.pi*CUT90*np.prod(SCALE)*np.sqrt(np.linalg.det(V0))
                                    if np.linalg.eigvalsh(V0).min()>0 else np.nan)
        rows.append(out)
    table=pd.DataFrame(rows)
    print(table[['name','archived_se_lon','reconstructed_se_lon','archived_se_lat','reconstructed_se_lat','alternative_se_lat']].to_string(index=False))
    for s in ['se_lon','se_lat','corr']:
        np.testing.assert_allclose(table['reconstructed_'+s],table['archived_'+s],atol=1e-7,rtol=1e-6)
    table.to_csv(OUT/'uncertainty.csv',index=False,float_format='%.12g')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    calculate(p.parse_args().source)
