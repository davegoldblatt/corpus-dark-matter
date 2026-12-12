"""Independent implementation of Barjamovic et al. (QJE 2019), eqs. 6–8.

Coordinates are [longitude, latitude] degrees. Flows have origin rows and
destination columns. No diagonal observation enters either step.
"""
import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.special import logsumexp
from scipy.spatial.distance import cdist

SCALE = np.array([np.cos(np.deg2rad(37.9)), 1.]) * 10000/90
CUT90 = -2*np.log(.10)  # chi-square 2 degrees of freedom
CENTRE = np.array([35., 39.])
UNIT = SCALE/100

def shares(C):
    sums = C.sum(axis=0)
    return np.divide(C, sums, out=np.zeros_like(C,dtype=float), where=sums!=0)

def profile_ppml(C, xy, known):
    """Eq. (6) PPML, profiling out destination effects.

    All-zero origins and all-zero destinations are limiting zero fixed effects.
    The returned first-stage influence terms align with the original matrix.
    """
    idx = np.flatnonzero(known)
    # step1_process.py removes zero-import cities from BOTH margins, recursively.
    while len(idx):
        active=C[np.ix_(idx,idx)].sum(axis=0)>0
        if active.all(): break
        idx=idx[active]
    counts = C[np.ix_(idx,idx)]
    y = shares(counts)
    i = idx[counts.sum(axis=1)>0]
    j = idx[counts.sum(axis=0)>0]
    s = y[counts.sum(axis=1)>0][:,counts.sum(axis=0)>0]
    mask = i[:,None] != j[None,:]
    feature = -np.log(np.where(mask,cdist(xy[i]*SCALE,xy[j]*SCALE)/100,1))
    def obj(theta):
        utility = np.where(mask, feature * theta[0] + np.r_[theta[1:],0][:,None], -np.inf)
        logp = utility - logsumexp(utility,axis=0)
        p = np.exp(logp)
        residual = p - s
        grad = np.r_[(residual*feature).sum(),residual.sum(1)[:-1]]
        return -(logp[mask]*s[mask]).sum(),grad
    sol = minimize(obj, np.r_[1.,np.zeros(len(i)-1)],jac=True,
                   method='BFGS',options={'gtol': 1e-10,'maxiter':500})
    if max(abs(sol.jac))>1e-6:
        raise RuntimeError('First-stage PPML did not converge')
    zeta = sol.x[0]
    utility = np.where(mask,feature*zeta+np.r_[sol.x[1:],0][:,None], -np.inf)
    p = np.exp(utility-logsumexp(utility,axis=0))
    orig, dest = np.where(mask)
    design = np.c_[feature[mask],np.eye(len(i))[orig,:-1],np.eye(len(j))[dest]]
    inf = design @ np.linalg.pinv((design.T * p[mask]) @ design)[0] * (s[mask]-p[mask])
    influence = np.zeros_like(C,dtype=float)
    influence[i[orig],j[dest]] = inf
    return zeta,influence

class Gravity:
    """All 600 directed shares. Parameters: log alpha ratios, then free x,y pairs."""
    def __init__(self,C,xy,unknown,zeta,reference):
        self.n=n=len(C)
        self.C=C
        self.y = shares(C)
        if np.any(C.sum(axis=0)==0):
            raise ValueError("No destination may have zero total incoming flow")
        self.free = np.flatnonzero(unknown)
        self.xy=(xy-CENTRE)*UNIT
        self.xy[self.free]=np.nan
        self.zeta=zeta
        self.ref=reference
        self.params=np.delete(np.arange(n),reference)
        self.k=n-1
        self.p=self.k+2*len(self.free)
        self.diag=np.diag_indices(n)
        self.all=np.arange(n)
        self.alphaDesign=np.eye(n)[:,self.params]

    def unpack(self,x):
        pos=self.xy.copy()
        pos[self.free]=x[self.k:].reshape(-1,2)
        loga=np.zeros(self.n)
        loga[self.params]=x[:self.k]
        return loga,pos

    def model(self,x):
        loga,pos=self.unpack(x)
        dx=pos[:,0,None]-pos[None,:,0]
        dy=pos[:,1,None]-pos[None,:,1]
        d2=np.maximum(dx*dx+dy*dy,1e-20)
        d2[self.diag]=1
        logd=.5*np.log(d2)
        score=loga[:,None]-self.zeta*logd
        score[self.diag]=-np.inf
        f=np.exp(score-score.max(0))
        p=f/f.sum(0)
        return p,dx,dy,d2,logd

    def residual(self,x):
        return (self.model(x)[0]-self.y).ravel()

    def loss_grad(self,x):
        p,dx,dy,d2,_=self.model(x)
        e=p-self.y
        da=2*p*(e-(p*e).sum(0))
        w=(da+da.T)*(-self.zeta/d2)
        grad=np.empty(self.p)
        grad[:self.k]=da.sum(1)[self.params]
        grad[self.k::2]=(w*dx).sum(1)[self.free]
        grad[self.k+1::2]=(w*dy).sum(1)[self.free]
        return np.sum(e**2),grad

    def jac_z(self,x):
        """Derivative of fitted shares w.r.t. zeta and all other parameters."""
        p,dx,dy,d2,logd=self.model(x)
        v=np.zeros((1+self.p,self.n,self.n))
        v[0]=-logd
        v[1:self.n]=self.alphaDesign.T[:,:,None]
        for k,d in enumerate([dx,dy]):
            g=-self.zeta*d/d2
            rows=np.arange(self.n+k,1+self.p,2)
            v[rows,self.free,:]=g[self.free,:]
            v[rows,:,self.free]=g[self.free,:]
        v*=p
        v-=v.sum(axis=1)[:,None,:]*p
        return v.reshape(self.p+1,-1).T

    def jac(self,x):
        return self.jac_z(x)[:,1:]

    def sandwich(self,x,inf_zeta):
        """Two-step linearized robust covariance. Influence is per ordered pair."""
        J=self.jac_z(x)
        B=np.linalg.pinv(J[:,1:],rcond=1e-12)
        inf=-B*self.residual(x) - (B@J[:,0])[:,None]*inf_zeta.ravel()
        return inf@inf.T

    def starts(self,k=16,seed=12345):
        """Graph-harmonic coordinates plus jitter, then bounded uniform starts."""
        rng=np.random.default_rng(seed)
        W=self.C+self.C.T
        L=np.diag(W.sum(1))-W
        known=np.setdiff1d(self.all,self.free)
        A=L[np.ix_(self.free,self.free)]
        b=-L[np.ix_(self.free,known)]@self.xy[known]
        harm=np.linalg.lstsq(A,b,rcond=None)[0]
        y=self.y.sum(1)
        for trial in range(k):
            if trial%4==3:
                low=np.nanmin(self.xy,0)-.2
                high=np.nanmax(self.xy,0)+.2
                pos=rng.uniform(low,high,harm.shape)
            else:
                pos=harm+rng.normal(size=harm.shape)*[.06,.36,.95][trial%4]
            init=np.log(y+.001)+rng.normal(size=self.n)*[0,.5,1.,.5][trial%4]
            yield np.r_[init[self.params]-init[self.ref],pos.ravel()]

    def decoded(self,x):
        loga,pos=self.unpack(x)
        return 100*np.exp(loga),pos/UNIT+CENTRE

def evaluate_ellipse(estimate,truth,cov_degrees):
    delta=(estimate-truth)*SCALE
    V=cov_degrees*SCALE[:,None]*SCALE
    area=np.pi*CUT90*np.sqrt(max(0,np.linalg.det(V)))
    if np.linalg.eigvalsh(V).min()<=0:
        raise ValueError('Singular confidence ellipse')
    md2=delta@np.linalg.solve(V,delta)
    return dict(error_km=np.linalg.norm(delta),area_km2=area,covered=int(md2<=CUT90),mahal_sq=md2)

def city_size(alpha,xy,zeta):
    """QJE eq. (11), without the arbitrary common size normalization."""
    d=cdist(xy*SCALE,xy*SCALE)
    np.fill_diagonal(d,30.)
    return alpha**1.25*((d**(-zeta))@alpha)

def fit_free(g,starts,lo_deg,hi_deg,n_polish=3):
    """Multiple deterministic starts then constrained trust-region polishing.

    Retain the full spread of start objectives. The target coordinate never
    enters the ranking. Box constraints use the same geographical bounds
    for every target. Very small exporter effects can approach zero.
    """
    def limits(value,edge):
        return np.r_[np.full(g.k,value),np.tile((np.asarray(edge)-CENTRE)*UNIT,len(g.free))]
    lo,hi=limits(-34.,lo_deg),limits(25.,hi_deg)
    bounds=list(zip(lo,hi))
    sols=[]
    for s in starts:
        sol=minimize(g.loss_grad,np.clip(s,lo,hi),method='L-BFGS-B',jac=True,
                     bounds=bounds,options={'maxiter':1000,'ftol':1e-11,'maxcor':18,'gtol':1e-8})
        if np.isfinite(sol.fun): sols.append(sol)
    if not sols: raise RuntimeError('No finite optimization results')
    sols.sort(key=lambda s:s.fun)
    best=sols[0].x
    bestval=sols[0].fun
    try:
        from .polish import LocalChart
    except ImportError:
        from polish import LocalChart
    polish=[]
    for sol in sols[:n_polish]:
        opt=least_squares(g.residual,sol.x,bounds=(lo,hi),jac=g.jac,
                          method='trf',x_scale='jac',max_nfev=400,
                          ftol=1e-12,xtol=1e-11,gtol=1e-10)
        q=opt.x
        converged,pg=bool(opt.success),float(opt.optimality)
        for _ in range(2):
            chart=LocalChart(g,q)
            proposal,c,p=chart.improve(lo,hi)
            if g.loss_grad(proposal)[0]>g.loss_grad(q)[0]+1e-13: break
            q=proposal
            converged,pg=c,p
        loss=float(g.loss_grad(q)[0])
        polish.append((loss,converged,pg))
        if loss < bestval:
            best=q
            bestval=loss
    return best,dict(loss=bestval,starts=len(sols),
                     near_best=sum(s.fun-bestval<.001 for s in sols),
                     starts_converged=sum(int(s.success) for s in sols),
                     max_start_loss=float(sols[-1].fun),
                     med_start_loss=float(np.median([s.fun for s in sols])),
                     best_start_loss=float(sols[0].fun),
                     polish_converged=sum(int(s[1]) for s in polish),
                     polish_score_norm=min(polish)[2] if polish else np.nan,
                     margin_degrees=float(np.minimum((best[g.k:]-lo[g.k:]).reshape(-1,2)/UNIT,
                                                       (hi[g.k:]-best[g.k:]).reshape(-1,2)/UNIT).min()))

def location_cov(g,cov,target):
    a=g.k+2*list(g.free).index(int(target))
    return cov[a:a+2,a:a+2]/UNIT[:,None]/UNIT

def fit_fold(C,xy,target,reference,lo,hi,nstarts=32,seed=1370):
    """No coordinate of a lost or held-out city is passed to the estimators."""
    sample=xy.copy()
    if target is not None: sample[target]=np.nan
    known=np.isfinite(sample).all(axis=1)
    z,inf=profile_ppml(C,sample,known)
    g=Gravity(C,sample,~known,z,reference)
    p,info=fit_free(g,g.starts(nstarts,seed),lo,hi)
    cov=g.sandwich(p,inf)
    alpha,fitxy=g.decoded(p)
    info.update(zeta=z,zeta_se=float(np.linalg.norm(inf)),
                rank=int(np.linalg.matrix_rank(g.jac(p))),nparams=g.p,
                condition=float(np.linalg.cond(g.jac(p))))
    distances=cdist(fitxy*SCALE,fitxy*SCALE)
    np.fill_diagonal(distances,np.inf)
    info.update(closest_pair_km=float(distances.min()),minimum_alpha=float(alpha.min()))
    if target is not None:
        info.update(held_nearest_km=float(distances[target].min()))
        V=location_cov(g,cov,target)
        stats=evaluate_ellipse(fitxy[target],xy[target],V)
        info.update(stats)
        info['rank_deficient']=int(info['rank']<info['nparams'])
        info['numerical_warning']=int(info['rank_deficient'] or info['polish_score_norm']>1e-4
                                      or info['closest_pair_km']<.001)
    return info,alpha,fitxy,{i:location_cov(g,cov,i) for i in g.free}
