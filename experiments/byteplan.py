"""One action per (layer,kv_head). Prices include FP16 multipliers and BF16 escapes."""
from pathlib import Path
import math,csv,sys
import numpy as np
ROOT=Path(__file__).resolve().parent
def load(path):
    with open(path,newline='') as f:return list(csv.DictReader(f))
def save(path,rows):
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def top(x,b):
    a=np.zeros(len(x),bool);a[np.argsort(-np.asarray(x),kind='stable')[:b]]=True
    return a
def readgrid(path):
    rows=load(path);heads=sorted(set((int(r['layer']),int(r['head'])) for r in rows))
    ends=sorted(set(int(r['length']) for r in rows));w=max(int(r['window']) for r in rows)+1
    fields=list(rows[0])[5:];z=np.full((w,len(heads),len(ends),len(fields)),np.nan)
    for r in rows:
        z[int(r['window']),heads.index((int(r['layer']),int(r['head']))),ends.index(int(r['length']))]=[float(r[k]) for k in fields]
    assert len(rows)==w*len(heads)*len(ends) and np.isfinite(z).all()
    return heads,{k:z[...,j] for j,k in enumerate(fields)}
def price(d,key):
    if key=='q4_high':return 2*d
    if key=='q4_base':w=d
    elif key.startswith(('fixed','tied')):w=int(key[4:] if key.startswith('tied') else key[5:])
    else:w=int(key.split('_')[1].lstrip('gls'))
    return d//2+2*(d//w)
def solve(loss,p,B):
    # Exact min convolution. dp stores minimum loss at or below each budget.
    cost=np.array(p,int);n=len(loss)
    assert B>=cost.min()*n
    B-=n*cost.min();cost-=cost.min()
    unit=math.gcd(*map(int,cost)) or 1;cost//=unit;B//=unit
    dp=np.zeros(B+1)
    choices=[]
    for v in loss:
        a=np.full((len(v),B+1),np.inf)
        for j,c in enumerate(cost):
            if c<=B:a[j,c:]=dp[:B+1-c]+v[j]
        choices.append(a.argmin(0));dp=a.min(0)
    out=[];best=dp[B]
    for row in choices[::-1]:
        j=row[B];out.append(j);B-=cost[j]
    out=np.array(out[::-1]);assert B>=0 and abs(loss[np.arange(n),out].sum()-best)<1e-9
    return out
def make(heads,x,d):
    n=len(heads);b=8 if n==112 and d==128 else math.ceil(n/8)
    B=(n-b)*(d//2+2)+b*d*2
    loss={k:a.mean((0,2)) for k,a in x.items()}
    a=loss['q4_base'];g=a-loss['q4_high']
    plan={}
    def pair(label,idx,lo='q4_base',hi='q4_high'):
        plan[label]=np.where(idx,hi,lo)
    pair('base',np.zeros(n,bool))
    pair('error',top(a,b));pair('gain',top(g,b))
    pair('floor',top((x['q4_base']-x['q4_high']).mean(0).min(-1),b))
    for w in [8,16]:
        for k in ['fixed'+str(w),'tied'+str(w),'q4_g'+str(w),'q4_ls'+str(w)]:
            plan[k]=np.repeat(k,n)
    # Low-cost, nearly uniform alternative. Choose between two widths only.
    lo,hi=('q4_g32','q4_g16') if n*price(d,'q4_g16')>B else ('q4_g16','q4_g8')
    num=min(n,(B-n*price(d,lo))//(price(d,hi)-price(d,lo)))
    assert 0<=num<=n
    pair('regular',np.arange(n)<num,lo,hi)
    pair('binarymean',top(loss[lo],num),lo,hi)
    pair('binarygain',top(loss[lo]-loss[hi],num),lo,hi)
    mx=['q4_base']+['q4_g'+str(w) for w in [64,32,16,8,4]]
    ls=['q4_ls'+str(w) for w in [d,64,32,16,8,4]]
    for label,keys in [('split',mx+['q4_high']),('joint',mx+ls+['q4_high'])]:
        p=np.array([price(d,k) for k in keys])
        z=np.stack([loss[k] for k in keys],1)
        idx=solve(z,p,B)
        plan[label]=np.array(keys)[idx]
        # Match the exact histogram of writer types and bytes. Stable ties by index.
        order=np.argsort(-a,kind='stable')
        alt=idx.copy();alt[order]=idx[np.argsort(-p[idx],kind='stable')]
        plan[label+'mean']=np.array(keys)[alt]
        assert sorted(plan[label+'mean'])==sorted(plan[label])
        assert p[idx].sum()<=B
    rows=[dict(layer=i,head=j,**{k:v[h] for k,v in plan.items()}) for h,(i,j) in enumerate(heads)]
    return B,rows,plan
def run(name,root=ROOT):
    path=root/(name+'_bits_cal.csv')
    assert all(r['corpus']=='validation' for r in load(path))
    heads,x=readgrid(path)
    d=128 if name in ('mis','q25') else 256
    B,rows,plan=make(heads,x,d)
    save(root/(name+'_bits_plan.csv'),rows)
    print(name,'budget',B)
    from collections import Counter
    for k in ['error','binarygain','split','joint']:
        print(name,k,sum(price(d,j) for j in plan[k]),dict(Counter(plan[k])))
if __name__=='__main__':
    for name in sys.argv[1:]:run(name)
