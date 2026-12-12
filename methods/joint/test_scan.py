"""Check native block scores against direct recomputation on asymmetric toy costs."""
import unittest
import numpy as np
from scipy.optimize import check_grad
from .model import configure,Kernel,scan,initialize,objective,shares


class Checks(unittest.TestCase):
    def test_scan(self):
        rng=np.random.default_rng(1950)
        native=configure()
        for n,m in [(5,17),(25,530)]:
            costs=rng.uniform(1,600,(m,m)).astype('float32')
            np.fill_diagonal(costs,0.)
            cells=rng.normal(size=(m,2))
            pos=rng.integers(0,m,n)
            pos[2]=pos[1] # two locations can use the same cell
            a=np.exp(rng.normal(size=n))
            counts=rng.integers(1,10,(n,n)).astype(float)
            np.fill_diagonal(counts,0)
            y=shares(counts)
            for metric in [None,costs]:
                k=Kernel(cells,1.83,metric)
                for t in [0,n-1]:
                    scores=scan(k,pos,a,y,t,native)
                    direct=[]
                    for j in range(m):
                        p=pos.copy()
                        p[t]=j
                        w=a[:,None]*k.square(p)
                        direct.append(np.square(shares(w)-y).sum())
                    np.testing.assert_allclose(scores,direct,atol=2e-12,rtol=2e-12)
                x=np.log(a[1:]/a[0])
                K=k.square(pos)
                error=check_grad(lambda v:objective(v,0,K,y)[0],lambda v:objective(v,0,K,y)[1],x)
                self.assertLess(error,1e-5)
                k.rows.cache_clear()

    def test_hidden(self):
        rng=np.random.default_rng(1)
        cells=rng.normal(size=(170,2))
        C=rng.uniform(0,50,(25,25))
        observed=rng.normal(size=(25,2))
        observed[14:]=np.nan
        starts=initialize(C,observed,cells,14)
        self.assertEqual(len(starts),6)
        for p,orders in starts:
            self.assertTrue((p>=0).all())
            self.assertTrue(all(np.array_equal(np.sort(o),np.arange(14,25)) for o in orders))

if __name__=='__main__':
    unittest.main()
