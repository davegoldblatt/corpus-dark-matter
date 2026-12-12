"""Adapt coordinates to nearly coincident cities in the NLLS surface."""
import numpy as np
from scipy.optimize import minimize

class LocalChart:
    """Polar offsets around close neighbors, with an optional log effect shift.

    If a city lies nearly on its partner the gradients can be huge even when
    the likelihood is insensitive to their common position. A disjoint set of
    close pairs uses angle and log-separation for the free member's location.
    Export propensities below the saturated-share limit are adjusted so that
    a change in separation preserves the within-pair gravity numerator.
    """
    def __init__(self,g,x):
        self.g=g
        p,dx,dy,d2,_=g.model(x)
        np.fill_diagonal(d2,np.inf)
        self.relations=[]
        self.y0=x.copy()
        rel={t:g.k+2*i for i,t in enumerate(g.free)}
        a={t:i for i,t in enumerate(g.params)}
        pairs=[(d2[t,j],t,j) for t in g.free for j in range(g.n) if d2[t,j]<.16**2]
        blocked=set()
        for d,t,j in sorted(pairs):
            if t in blocked or j in blocked: continue
            blocked.update([t,j])
            k=rel[t]
            adjusted=[a[u] for u,v in [(t,j),(j,t)] if u in a and p[u,v]<.9999]
            self.relations.append((k,rel.get(j),g.xy[j],adjusted))
            self.y0[k:k+2]=[.5*np.log(d),np.arctan2(dy[t,j],dx[t,j])]

    def decode(self,y):
        x=y.copy()
        for k,h,z,a in self.relations:
            parent=z if h is None else y[h:h+2]
            r=np.exp(y[k])
            x[k:k+2]=parent+r*np.array([np.cos(y[k+1]),np.sin(y[k+1])])
            x[a]+=self.g.zeta*(y[k]-self.y0[k])
        return x

    def objective(self,y):
        x=self.decode(y)
        f,v=self.g.loss_grad(x)
        for k,h,z,a in self.relations:
            parent=z if h is None else y[h:h+2]
            delta=x[k:k+2]-parent
            s=v[k:k+2].copy()
            if h is not None: v[h:h+2]+=s
            v[k]=s@delta+self.g.zeta*v[a].sum()
            v[k+1]=s[1]*delta[0]-s[0]*delta[1]
        return f,v

    def improve(self,lo,hi):
        lo_y=lo.copy()
        hi_y=hi.copy()
        for k,h,z,a in self.relations:
            lo_y[k:k+2]=[-17.,-100.]
            hi_y[k:k+2]=[2.,100.]
        sol=minimize(self.objective,self.y0,method='L-BFGS-B',jac=True,bounds=list(zip(lo_y,hi_y)),
                options={'ftol':1e-15,'gtol':1e-9,'maxiter':2000,'maxcor':35})
        x=self.decode(sol.x)
        if np.any(x[self.g.k:]<lo[self.g.k:]) or np.any(x[self.g.k:]>hi[self.g.k:]):
            return self.decode(self.y0),False,float(np.linalg.norm(self.objective(self.y0)[1],np.inf))
        return x,bool(sol.success),float(np.linalg.norm(sol.jac,np.inf))
