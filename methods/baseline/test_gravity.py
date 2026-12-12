import numpy as np
from scipy.optimize._numdiff import approx_derivative
try:
    from .gravity import Gravity,SCALE,profile_ppml,shares,evaluate_ellipse,CUT90
except ImportError:
    from gravity import Gravity,SCALE,profile_ppml,shares,evaluate_ellipse,CUT90

def fixture():
    r=np.random.default_rng(1)
    xy=np.array([35,39])+r.normal(size=(12,2))
    C=r.integers(0,6,size=(12,12))
    np.fill_diagonal(C,0)
    return C,xy

def test_jac_and_normalization():
    C,xy=fixture()
    g=Gravity(C,xy,np.arange(12)%3==0,1.9,1)
    x=next(g.starts())
    val,grad=g.loss_grad(x)
    assert np.isclose(val,g.residual(x)@g.residual(x))
    np.testing.assert_allclose(g.jac(x),approx_derivative(g.residual,x),atol=1e-7)
    np.testing.assert_allclose(grad,2*g.residual(x)@g.jac(x),atol=1e-8)
    p=g.model(x)[0]
    np.testing.assert_allclose(p.sum(0),1)
    assert np.all(np.diag(p)==0)

def test_holdout_does_not_leak():
    C,xy=fixture()
    known=np.arange(12)%4!=0
    z1,f1=profile_ppml(C,xy,known)
    g1=Gravity(C,xy,~known,z1,0)
    xy[~known]=np.nan
    z2,f2=profile_ppml(C,xy,known)
    g2=Gravity(C,xy,~known,z2,0)
    assert z1==z2
    np.testing.assert_array_equal(f1,f2)
    np.testing.assert_array_equal(next(g1.starts()),next(g2.starts()))

def test_ppml_recovery():
    C,xy=fixture()
    d=np.linalg.norm((xy[:,None]-xy[None,:])*SCALE,axis=2)
    np.fill_diagonal(d,np.inf)
    C=(np.arange(len(xy))+1)[:,None]*d**-1.738
    z,inf=profile_ppml(C,xy,np.ones(len(C),bool))
    assert abs(z-1.738)<1e-6
    assert np.max(np.abs(inf))<1e-6

def test_ellipse():
    truth=np.array([35.,39.])
    u=evaluate_ellipse(truth+1/SCALE,truth,np.diag(1/SCALE**2))
    assert np.isclose(u['area_km2'],np.pi*CUT90)
    assert np.isclose(u['mahal_sq'],2.)
    assert u['covered']==1

def test_exact_known_solution():
    C,xy=fixture()
    d=np.linalg.norm((xy[:,None]-xy[None,:])*SCALE,axis=2)
    np.fill_diagonal(d,np.inf)
    a=np.arange(len(xy))+1
    C=a[:,None]*d**-1.738
    unknown=np.arange(len(C))<3
    g=Gravity(C,xy,unknown,1.738,0)
    p=np.r_[np.log(a[1:]),g0(xy[unknown]).ravel()]
    np.testing.assert_allclose(g.residual(p),0,atol=1e-12)
    np.testing.assert_allclose(g.decoded(p)[1],xy,atol=1e-12)

def g0(xy):
    return (xy-[35,39])*SCALE/100

def test_local_chart():
    try:
        from .polish import LocalChart
    except ImportError:
        from polish import LocalChart
    C,xy=fixture()
    g=Gravity(C,xy,np.arange(12)<3,2,0)
    pt=next(g.starts())
    pt[g.k:g.k+2]=g.xy[4]+[.01,-.006]
    pt[g.k+2:g.k+4]=pt[g.k+4:g.k+6]+[.02,-.005]
    chart=LocalChart(g,pt)
    assert len(chart.relations)==2
    np.testing.assert_allclose(chart.decode(chart.y0),pt)
    val,grad=chart.objective(chart.y0)
    np.testing.assert_allclose(grad,approx_derivative(lambda v:chart.objective(v)[0],chart.y0).reshape(-1),atol=1e-6)

def test_signed_jacobian():
    try:
        from .conditioning import signed_jac
    except ImportError:
        from conditioning import signed_jac
    _,xy=fixture()
    alpha=np.arange(len(xy),dtype=float)+1
    alpha[5]=-.005
    free=np.array([2,4,5])
    def eval_at(v):
        coords=xy.copy()
        coords[free]=v[:6].reshape(2,-1).T
        vals=alpha.copy()
        vals[1:]=v[6:]
        return signed_jac(coords,vals,1.9,free,0)[0].ravel()
    x=np.r_[xy[free].T.ravel(),alpha[1:]]
    _,J=signed_jac(xy,alpha,1.9,free,0)
    np.testing.assert_allclose(J,approx_derivative(eval_at,x,abs_step=1e-6),atol=1e-7)
