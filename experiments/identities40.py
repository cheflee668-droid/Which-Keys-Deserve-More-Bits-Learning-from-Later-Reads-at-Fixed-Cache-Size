"""CPU checks of the centering, covariance and permutation identities.

The randomized cases exercise the algebra only. They are never counted as model
observations. Run with python identities40.py.
"""
import numpy as np
from itertools import permutations,product
rng=np.random.default_rng(1350791)
def phi(z):
    return np.expm1(z)-z
def kl(p,z):
    return np.log(p@np.exp(z))-p@z
def centered(p,z):
    return p@(z*z)-(p@z)**2
def check(x,y):
    np.testing.assert_allclose(x,y,atol=2e-11,rtol=2e-11)
def run():
    for _ in range(200):
        n=int(rng.integers(1,6));m=n+3
        p=rng.dirichlet(np.full(m,.65))
        Z=rng.normal(size=(m,3))
        Z[n:]=0
        z=Z[:,0]
        t=rng.normal()
        v=np.log(p@np.exp(z))
        check(p@phi(z-t),kl(p,z)+phi(v-t))
        check(p@((z-t)**2),centered(p,z)+(p@z-t)**2)
        check(kl(p,z),np.log1p(p[:n]@np.expm1(z[:n]))-p@z)
        L=phi(z[:n])
        check(np.mean([np.asarray(u)@L for u in permutations(p[:n])]),p[:n].sum()*L.mean())
        check(p@phi(z),p[:n].sum()*L.mean()+((p[:n]-p[:n].mean())@(L-L.mean())))
        cov=Z.T@(p[:,None]*Z)-np.outer(p@Z,p@Z)
        e=Z.sum(1)
        check(centered(p,e),np.trace(cov)+2*np.triu(cov,1).sum())
        assert abs(kl(p,e)-.5*centered(p,e))<=np.ptp(e)**3/6+1e-11
        P=p[:n].sum()
        c=np.zeros(m);c[:n]=t
        check(centered(p,c),P*(1-P)*t*t)
        W=rng.normal(size=(3,3,m))
        W[:,:,n:]=0
        C=np.stack([np.log(np.exp(W)@p)-W@p,phi(W)@p,.5*((W**2)@p-(W@p)**2),.5*((W**2)@p)])
        for k in [0,2]:
            totals=np.array([C[k:k+2,range(3),b].sum(1) for b in product(range(3),repeat=3) if sum(b)==3])
            x,y=totals.argmin(0);G=totals[:,1]-totals[:,0]
            assert -1.e-12<=totals[y,0]-totals[x,0]<=G[x]-G[y]+1e-11
    print('Identity checks passed.')
if __name__=='__main__':run()
