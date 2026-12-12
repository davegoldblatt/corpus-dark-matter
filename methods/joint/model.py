"""Joint placement of all unknowns by block descent over every candidate cell."""
import ctypes as ct
import functools
import platform
import subprocess
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from baseline.gravity import SCALE, shares

ROOT=Path(__file__).resolve().parent


def configure():
    # Build our project's small numerical kernel. No third-party code is executed.
    mode = '-dynamiclib' if platform.system()=='Darwin' else '-shared'
    out = ROOT/'private'/'score.dylib'
    out.parent.mkdir(exist_ok=True)
    subprocess.run(['c++','-std=c++17','-O3','-fno-math-errno','-fPIC',mode,
                    str(ROOT/'score.cpp'),'-o',str(out)],check=True)
    fn=ct.CDLL(str(out)).joint_scan
    fn.argtypes=[ct.c_int]*3+[ct.c_void_p]*6
    fn.restype=None
    return fn


class Kernel:
    """For candidate matrix D[origin,destination], return (K[i,:],K[:,i])."""
    def __init__(self,locations,exponent,terrain=None):
        self.xy=locations*SCALE
        self.z=exponent
        self.terrain=terrain
        self.rows=functools.lru_cache(maxsize=640)(self._row)

    def _row(self,i):
        def power(d):
            return np.power(np.maximum(10.,np.asarray(d,dtype=float))/100.,-self.z)
        if self.terrain is None:
            delta=self.xy-self.xy[i]
            w=power(np.sqrt(delta[:,0]**2+delta[:,1]**2))
            return w,w
        return power(self.terrain[i,:]),power(self.terrain[:,i])

    def square(self,pos):
        w=np.array([self.rows(int(i))[0][pos] for i in pos])
        np.fill_diagonal(w,0.)
        return w


def objective(loga,ref,K,y):
    a=np.exp(np.insert(loga,ref,0.))
    W=a[:,None]*K
    p=W/W.sum(axis=0)
    e=p-y
    grad=2*(p*(e-(e*p).sum(axis=0))).sum(axis=1)
    return (e*e).sum(),np.delete(grad,ref)


def profile(a,ref,K,y,iterations):
    x=np.log(np.delete(a,ref))
    sol=minimize(objective,x,args=(ref,K,y),method='L-BFGS-B',jac=True,
                 bounds=[(-30.,24.)]*len(x),
                 options={'maxiter':iterations,'gtol':1e-8,'ftol':1e-12,'maxls':50})
    if not np.isfinite(sol.fun):
        raise FloatingPointError('non-finite profiled loss')
    a=np.exp(np.insert(sol.x,ref,0.))
    return a,float(sol.fun),(int(not sol.success),int(sol.status==1))


def scan(kernel,pos,a,y,target,native):
    n=len(pos)
    assert 2<n<=25 and 0<=target<n
    m=len(kernel.xy)
    out=np.empty(m,dtype=np.float64)
    a=np.ascontiguousarray(a,dtype=np.float64)
    y=np.ascontiguousarray(y,dtype=np.float64)
    W=np.ascontiguousarray(a[:,None]*kernel.square(pos),dtype=np.float64)
    assert a.shape==(n,) and y.shape==W.shape==(n,n)
    # Keep owning arrays alive until the foreign call returns.
    rows=[kernel.rows(int(i)) for i in pos]
    assert all(z.dtype==np.float64 and z.shape==(m,) and z.flags.c_contiguous for pair in rows for z in pair)
    fwd=np.array([pair[0].ctypes.data for pair in rows],dtype=np.uintp)
    rev=np.array([pair[1].ctypes.data for pair in rows],dtype=np.uintp)
    native(n,m,int(target),*(x.ctypes.data for x in (fwd,rev,a,y,W,out)))
    assert np.isfinite(out).all()
    return out


def initialize(C,observed,cells,k):
    """Six starts x 12 node schedules. No hidden coordinates are arguments."""
    known=np.flatnonzero(np.isfinite(observed).all(axis=1))
    free=np.flatnonzero(~np.isfinite(observed).all(axis=1))
    tree=cKDTree(cells*SCALE)
    pos=np.full(len(C),-1,dtype=int)
    pos[known]=tree.query(observed[known]*SCALE)[1]
    W=C+C.T
    L=np.diag(W.sum(axis=1))-W
    rhs=-L[np.ix_(free,known)]@(cells[pos[known]]*SCALE)
    center=np.linalg.lstsq(L[np.ix_(free,free)],rhs,rcond=None)[0]
    rng=np.random.default_rng(20261212+int(k))
    starts=[]
    for sd in [0,20,50,100,200,None]:
        p=pos.copy()
        if sd is not None:
            jitter=rng.normal(0,sd,size=center.shape)
            p[free]=tree.query(center+jitter)[1]
        else:
            p[free]=rng.integers(0,len(cells),size=len(free))
        orders=[rng.permutation(free) for _ in range(12)]
        starts.append((p,orders))
    return starts


def solve(C,ref,kernel,starts,native,target,area,iterations=250):
    y=np.ascontiguousarray(shares(C),dtype=float)
    initial=y.sum(axis=1)+.001
    initial=initial/initial[ref]
    sols=[]
    for idx,(start,orders) in enumerate(starts):
        pos=start.copy()
        a,loss,(failed,limited)=profile(initial,ref,kernel.square(pos),y,iterations)
        converged=False
        for step,order in enumerate(orders):
            old=loss
            for t in order:
                score=scan(kernel,pos,a,y,t,native)
                best=int(np.argmin(score))
                if score[best]<score[pos[t]]-1e-10:
                    pos[t]=best
            a,loss,(f,l)=profile(a,ref,kernel.square(pos),y,iterations)
            limited+=l
            failed+=f
            if loss>old+1e-7:
                raise RuntimeError('loss increased beyond numerical tolerance')
            if old-loss<1e-7:
                converged=True
                break
        sols.append((loss,pos,a,dict(start=idx,loss=loss,sweeps=step+1,
                         converged=int(converged),profile_warnings=failed,iteration_limits=limited,last_drop=old-loss)))
    best=min(sols,key=lambda s:s[0])
    loss,pos,a,chosen=best
    score=scan(kernel,pos,a,y,target,native)
    assert abs(score[pos[target]]-loss)<1e-8
    df=len(C)*(len(C)-2)-(len(C)-1)-2*len(starts[0][1][0])
    density=np.exp(-.5*(score-score.min())*df/loss)
    mass=density*area
    mass/=mass.sum()
    order=np.argsort(-density)
    edge=order[np.searchsorted(np.cumsum(mass[order]),.90)]
    selected=density>=density[edge]
    point=pos[target]
    spread=np.array([np.linalg.norm(kernel.xy[p[target]]-kernel.xy[point]) for _,p,_,_ in sols])
    diag=dict(sse=loss,df=df,start=chosen['start'],sweeps=chosen['sweeps'],
              converged=chosen['converged'],max_start_spread_km=float(spread.max()),
              median_start_spread_km=float(np.median(spread)),best_vs_worst_sse=sols[np.argmax([s[0] for s in sols])][0]-loss,
              converged_starts=sum(s[3]['converged'] for s in sols),
              alpha_warnings=sum(s[3]['profile_warnings'] for s in sols),
              conditional_improvement=float(loss-score.min()),
              area_km2=float(area[selected].sum()))
    return point,selected,mass,diag,[s[3] for s in sols]
