"""Verify the anonymized release in a fresh directory. Uses only NumPy."""
import numpy as np
import hashlib,sys,tempfile,shutil,csv
from pathlib import Path
import audit50 as a
import plots50
from dp43 import solve
root=Path(__file__).resolve().parent

def head_solve(cost):
    # Independent recurrence indexed by actual bits, processing all heads.
    X=cost.reshape(-1,128,3)
    n=len(X)
    row=np.full((n,257),np.inf)
    row[:,0]=0
    trace=[]
    for j in range(128):
        nxt=np.full_like(row,np.inf)
        back=np.zeros_like(row,np.uint8)
        for width in (1,2,3):
            item=row[:,:-width]+X[:,j,width-1,None]
            better=item<nxt[:,width:]
            back[:,width:][better]=width
            np.minimum(nxt[:,width:],item,out=nxt[:,width:])
        trace.append(back);row=nxt
    s=np.full(n,256,int)
    ans=[]
    for back in reversed(trace):
        w=back[np.arange(n),s]
        ans.append(w);s-=w
    assert np.all(s==0)
    return np.stack(ans[::-1],1).reshape(cost.shape[:-1])

def maps():
    for tag in a.names:
        record=np.load(a.src/(tag+'_plan50.npz'),allow_pickle=False)
        assert len(record['header'])==dict(mini=35,q25=35,q38=18,ll=1,mis=9)[tag]
        for j,k in enumerate(['Paired','MSE','Flat']):
            assert np.array_equal(head_solve(record['scores'][:,j]),record[k]),(tag,k)
        for rate in (2,3,4):
            h,l,p=solve(record['curve'],rate)
            if rate==2:
                assert np.array_equal(h,record['Head'])
                assert np.array_equal(l,record['Layer'])
            assert np.array_equal(p,record['Pool' if rate==2 else f'Pool{rate}'])
        print(tag,'verified channel maps')

def main():
    assert __debug__, 'run without -O'
    for x in a.read(root/'manifest50.csv'):
        name=x['file']
        p=root/name
        assert p.resolve().is_relative_to(root) and hashlib.sha256(p.read_bytes()).hexdigest()==x['sha256'],name
    maps()
    with tempfile.TemporaryDirectory() as work:
        a.out=plots50.out=Path(work)
        a.audit()
        plots50.fig1()
        plots50.fig2()
        original=root/'generated50'
        assert set(f.name for f in a.out.iterdir())==set(f.name for f in original.iterdir())
        for f in sorted(a.out.iterdir()):
            other=original/f.name
            if f.suffix=='.tex':
                assert f.read_bytes()==other.read_bytes(),f.name
            else:
                x,y=a.read(f),a.read(other)
                assert len(x)==len(y) and set(x[0])==set(y[0])
                for row,saved in zip(x,y):
                    for k,v in row.items():
                        if v!=saved[k]:
                            assert np.isclose(float(v),float(saved[k]),atol=1e-10,rtol=1e-10),(f.name,k,v,saved[k])
        print('Verified',len(list(a.out.iterdir())),'recomputed artifacts including',len(a.samples),'paired comparisons.')
if __name__=='__main__':main()
