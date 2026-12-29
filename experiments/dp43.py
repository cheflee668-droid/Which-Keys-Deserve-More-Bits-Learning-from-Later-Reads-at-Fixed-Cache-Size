"""Exact global allocation on a 32-bit grid per head. CPU, only NumPy required."""
import numpy as np
def solve(c,rate):
    # c: layers, heads, channel, candidate. Each channel uses r-1, r or r+1.
    L,H,D,_=c.shape
    assert D==128 and rate in (2,3,4) and np.isfinite(c).all()
    src=c.reshape(-1,D,5)[:,:,rate-2:rate+1]
    n=L*H; grid=np.arange(-64,65,32)
    costs=np.full((n,193),np.inf);costs[:,0]=0
    trace=np.empty((D,n,193),np.int8)
    for j in range(D):
        a=costs+src[:,j,0,None]; trace[j].fill(0)
        for k in [1,2]:
            b=costs[:,:-k]+src[:,j,k,None]
            take=b<a[:,k:]
            trace[j,:,k:][take]=k
            np.minimum(a[:,k:],b,out=a[:,k:])
        costs=a
    front=costs[:,128+grid]
    def reduce(nhead):
        batches=n//nhead;C=front.reshape(batches,nhead,-1)
        size=2*nhead+1
        d=np.full((batches,size),np.inf); d[:,0]=0.
        hist=np.empty((nhead,batches,size),np.int8)
        for j in range(nhead):
            a=d+C[:,j,0,None]
            hist[j].fill(0)
            for k in range(1,min(5,size)):
                p=d[:,:-k]+C[:,j,k,None]
                hist[j,:,k:][p<a[:,k:]]=k
                np.minimum(a[:,k:],p,out=a[:,k:])
            d=a
        t=np.full(batches,2*nhead); out=[]
        for row in hist[::-1]:
            k=row[np.arange(batches),t];t-=k;out.append(k)
        assert not t.any()
        return np.stack(out[::-1],1).flatten()
    def decode(alloc):
        t=128+grid[alloc];out=[]
        for a in trace[::-1]:
            b=a[np.arange(n),t];t-=b;out.append(b+rate-1)
        assert not t.any()
        plan=np.stack(out[::-1],1)
        assert np.array_equal(plan.sum(1),128*rate+grid[alloc])
        assert plan.sum()==n*128*rate
        s=np.take_along_axis(src,(plan-rate+1)[...,None],axis=2).sum((1,2))
        assert np.allclose(s,front[np.arange(n),alloc])
        return plan.reshape(L,H,128)
    y=[decode(a) for a in (np.full(n,2),reduce(H),reduce(n))]
    assert np.all(y[1].sum((1,2))==128*H*rate)
    a=[np.take_along_axis(c,(v-1)[...,None],axis=-1).sum() for v in y]
    assert a[0]+1e-8>=a[1] and a[1]+1e-8>=a[2]
    return y
def plans(cost):
    out={}
    for j in [2,3,4]:
        head,layer,pool=solve(cost[0,1],j)
        out['Fixed'+str(j)]=np.full_like(head,j)
        out['Head'+str(j)]=head
        out['Pool'+str(j)]=pool
        if j==2:out['Layer2']=layer
    for tag,i,k in [('Long',1,1),('Flat',0,2),('Raw',0,0)]:
        head,_,pool=solve(cost[i,k],2)
        out[tag+'Head2']=head;out[tag+'Pool2']=pool
    return out
