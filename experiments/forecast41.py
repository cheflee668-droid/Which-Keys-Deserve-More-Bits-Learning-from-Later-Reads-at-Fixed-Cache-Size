"""No decoder labels enter the ranking. The only inputs are the two calibration grids."""
from pathlib import Path
import numpy as np,json,csv,sys
def read(q):
    with q.open(encoding='utf8',newline='') as s:return list(csv.DictReader(s))
def predict(tag,root=Path('.')):
    old=read(root/'measure38'/(tag+'_layout.csv'))
    ref=[x for x in old if x['rule']=='Mass']
    W=np.array([int(x['bits']) for x in ref]).reshape(-1,128)
    C=np.array([[float(x[k]) for k in ('one','two','three')] for x in ref]).reshape(-1,128,3)
    f=[x for x in read(root/'measure40'/(tag+'_cost40.csv')) if x['rule']=='Flat']
    assert len(f)==len(W)
    for i,r in enumerate(f):
        assert all(r[k]==ref[i*128][k] for k in ['layer','head'])
    F=np.array([list(map(int,x['bits'][1:])) for x in f])
    U=np.array([json.loads(x['cost']) for x in f])
    d=1+max(int(x['layer']) for x in f)
    def score(x,b):return np.take_along_axis(x,b[:,:,None]-1,axis=2).sum((1,2))
    own=score(C,W)
    excess=score(C,F)-own
    price=score(U,W)-score(U,F)
    assert np.all(excess>=-1e-8) and np.all(price>=-1e-8)
    def agg(a):return a.reshape(d,-1).sum(1)
    gap=agg(excess)
    rank=gap.argsort(kind="stable")[::-1].argsort()
    return dict(base=agg(own),gap=gap,price=agg(price),change=agg((F!=W).sum(1)),rank=rank,selected=rank<d//4)
if __name__=='__main__':
    for tag in ['mini','q25','ll','q38','mis']:
        a=predict(tag,Path(sys.argv[1]))
        hi=a['selected']
        print(tag,100*a['gap'].sum()/a['base'].sum(),100*a['gap'][hi].sum()/a['gap'].sum(),np.where(hi)[0])
