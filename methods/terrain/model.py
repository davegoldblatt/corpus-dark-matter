"""Conditional Poisson gravity, fitted from anchors in a training fold only."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

SCALE = np.array([np.cos(np.radians(37.9)), 1.0])*10000/90
SEED = 2019


def logcost(km):
    a = np.asarray(km)
    if not np.isfinite(a).all() or (a < 0).any():
        raise ValueError('A training cost is disconnected or invalid')
    return np.log(np.maximum(a, 10.) / 100.)


@dataclass
class Fit:
    exponent: float
    origin: np.ndarray
    destination: np.ndarray
    score_max: float


def objective(t, counts, cost, usable=None):
    # Each flow has a source effect and a destination effect. Exclude self-pairs.
    n = len(counts)
    alpha = t[2:2+n]
    delta = t[2+n:]
    eta = t[0] - t[1]*cost + alpha[:, None] + delta
    np.fill_diagonal(eta, 0.)
    mu = np.exp(eta)
    np.fill_diagonal(mu, 0.)
    if usable is not None:
        mu[~usable]=0.
    resid = mu-counts
    score = np.r_[resid.sum(), -(resid*cost).sum(), resid.sum(axis=1), resid.sum(axis=0)]
    # Gaussian log effect regularization fixes both location gauges.
    score[2:] += t[2:] / 4
    return (mu-counts*eta).sum() + np.dot(t[2:], t[2:])/8., score


def fit(counts, directed_km, usable=None):
    n = len(counts)
    assert counts.shape == directed_km.shape == (n, n)
    if usable is not None:
        counts=np.where(usable,counts,0.)
    if np.any(counts < 0) or counts.trace() or counts.sum() <= 0:
        raise ValueError('Use nonnegative directed trips and no diagonal')
    start = np.r_[np.log(counts.sum()/(n*(n-1))), 1., np.zeros(2*n)]
    sol = minimize(objective, start, args=(counts, logcost(directed_km), usable),
                   method='L-BFGS-B', jac=True,
                   bounds=[(None,None), (0.,5.)]+[(None,None)]*(2*n),
                   options={'gtol':1e-8,'ftol':1e-14,'maxiter':1000,'maxls':50})
    grad = sol.jac.copy()
    if (sol.x[1]==0 and grad[1]>0) or (sol.x[1]==5 and grad[1]<0):
        grad[1] = 0
    if not sol.success or abs(grad).max() > 2.e-4:
        raise RuntimeError((sol.message,abs(grad).max()))
    return Fit(sol.x[1], sol.x[2:2+n], sol.x[2+n:], abs(grad).max())


def log_probabilities(fitted, in_cost, out_cost, allowed=None):
    """Both cost arrays index training anchors by cells, opposite graph directions."""
    incoming = fitted.origin[:, None] - fitted.exponent*logcost(in_cost)
    outgoing = fitted.destination[:, None] - fitted.exponent*logcost(out_cost)
    if allowed is not None:
        if not allowed.any():
            return np.empty((0,in_cost.shape[1]))
        incoming=incoming[allowed]
        outgoing=outgoing[allowed]
    return np.vstack([s-logsumexp(s,axis=0) for s in (incoming, outgoing)])


def geomedian(xy, mass):
    """Modified Weiszfeld iteration for the point minimizing expected km error."""
    x = np.dot(mass,xy)
    for _ in range(600):
        d = np.hypot(xy[:,0]-x[0],xy[:,1]-x[1])
        hits = d < 1.e-8
        w = np.divide(mass,d,out=np.zeros_like(mass),where=~hits)
        if w.sum() == 0:
            return x
        dx = np.dot(w,xy)/w.sum() - x
        if hits.any():
            adj = np.linalg.norm(dx) * w.sum()
            if adj <= mass[hits].sum():
                return x
            dx *= 1-mass[hits].sum()/adj
        if np.linalg.norm(dx)<1.e-5:
            return x
        x += dx
    # Rare cases near a point of support can converge very slowly.
    def fun(v):
        return np.dot(mass, np.hypot(xy[:,0]-v[0], xy[:,1]-v[1]))
    out = minimize(fun,x,method='Nelder-Mead',options={'xatol':1.e-6,'fatol':1.e-8})
    if not out.success:
        raise ArithmeticError('Spatial median did not converge')
    return out.x


@dataclass
class Prediction:
    point: np.ndarray
    mass: np.ndarray
    selected: np.ndarray
    area: float


def summarize(ll, coord, area, return_point=True):
    if len(coord)!=len(area) or len(ll)!=len(area) or not np.isfinite(ll).any():
        raise ValueError('Invalid likelihood or empty support')
    m = np.exp(ll-ll.max())*area
    m /= m.sum()
    order = np.argsort(-ll)
    cut = ll[order[np.searchsorted(np.cumsum(m[order]),.90)]]
    region = ll >= cut
    point = geomedian(coord*SCALE,m) if return_point else None
    return Prediction(point,m,region,area[region].sum())


def thinning(recs,cap,seed,replications=50):
    if (recs!=recs.astype(int)).any():
        raise ValueError('Thin integer observations only')
    n = int(recs.sum())
    if n <= cap:
        return recs[None,:]
    return np.random.default_rng(seed).multivariate_hypergeometric(
            recs.astype(int), int(cap), size=replications)
