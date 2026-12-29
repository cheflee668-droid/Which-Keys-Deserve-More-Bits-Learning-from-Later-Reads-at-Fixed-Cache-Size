"""No GPU required. Fit the affine menus on the four validation segments only."""
import csv,sys
from collections import defaultdict,Counter
def plans(rows):
    A=defaultdict(Counter)
    for r in rows:
        key=int(r['layer']),int(r['head']),r['kv'],r['axis']
        if 'cross' in r:A[key]['cross']+=float(r['cross'])
        for f in ['risk0','risk1','risk2','floor','mse0','mse1','mse2','count']:A[key][f]+=float(r[f])
    if 'cross' in rows[0]:
        for d in A.values():
            x,y,z=d['risk0'],d['risk1'],d['cross']
            alpha=max(0.,min(1.,(x-z)/max(x+y-2*z,1.e-25)))
            d['shared']=(1-alpha)**2*x+alpha*alpha*y+2*alpha*(1-alpha)*z
            tol=max(1.e-8,1.e-5*min(x,y))
            assert d['floor']<=d['shared']+tol and d['shared']<=min(x,y)+tol
    opts={'flex':('f',),'rot':('r',),'kivi':('t',),'auto':('f','t','r')}
    out={}
    for menu,axes in opts.items():
        for mode in ['cert','free','mse','rank','score']+(['joint','order','base'] if 'cross' in rows[0] else []):
            items={}
            for i,j,side in sorted({k[:3] for k in A}):
                candidates=[]
                for ax in axes:
                    ax='f' if side=='v' and ax=='t' else ax
                    d=A[i,j,side,ax]
                    assert d['count']==4
                    hit=d['risk2']<d['shared' if mode in ('joint','order','base') else 'floor']
                    if mode=='mse':r='mse';M=3
                    else:r='risk';M=3 if mode=='free' or hit else 2
                    q=min(range(M),key=lambda t:d[r+str(t)])
                    candidates.append((d[r+str(q)],ax,q))
                _,ax,q=min(candidates)
                items[i,j,side]=ax+str(q)
            if mode in ('rank','score','order','base'):
                # Fix axis for every head. Match the exact action histogram within each tensor and axis.
                for side in ('k','v'):
                    for ax in 'ftr':
                        group=[k for k,v in items.items() if k[2]==side and v[0]==ax]
                        vals=sorted([items[k] for k in group],reverse=True)
                        metric='mse0' if mode in ('rank','order') or side=='v' else 'risk0'
                        for k,val in zip(sorted(group,key=lambda k:-A[(*k,ax)][metric]),vals):items[k]=val
            out[menu+'_'+mode]=items
        for t in range(3):
            if menu=='auto':continue
            out[menu+'_a'+str(t)]={k:v[0]+str(t) for k,v in out[menu+'_cert'].items()}
    return out
def load18(f):
    with open(f) as h:return plans(list(csv.DictReader(h)))
if __name__=='__main__':
    for path in sys.argv[1:]:
        for p,t in load18(path).items():print(p,Counter(t.values()))

def envelope(d):
    # Minimum of the maximum of three supporting lines on [0,1].
    lines=[(d['f'+j]-x*d['d'+j],d['d'+j]) for x,j in [(0.,'0'),(.5,'m'),(1.,'1')]]
    grid=[0.,1.]
    for i,(u,b) in enumerate(lines):
        for t,c in lines[i+1:]:
            if b!=c and 0<=(t-u)/(b-c)<=1:grid.append((t-u)/(b-c))
    return max(0.,min(max(a+b*x for a,b in lines) for x in grid))
def curves(rows):
    rows=list(rows)
    tot=defaultdict(Counter)
    for d in rows:
        if d['kv']=='k':
            key=tuple(d[x] for x in ['layer','head','axis'])
            for field in 'f0 d0 f1 d1 f2 d2 fm dm'.split():tot[key][field]+=float(d[field])
    out={}
    for ax,axes in [('auto','ftr'),('rot','r'),('kivi','t')]:
        for mode in ['kl','plain','sort','only','all']:
            vals={}
            for i,j in sorted({k[:2] for k in tot},key=lambda k:tuple(map(int,k))):
                cand=[]
                for a in axes:
                    d=tot[i,j,a]
                    lo=envelope(d)
                    assert lo<=min(d['f0'],d['f1'],d['fm'])+1.e-3
                    v=min(range(3 if mode=='plain' or (mode!='only' and d['f2']<lo) else 2),key=lambda k:d['f'+str(k)])
                    cand.append((d['f'+str(v)],a,v))
                _,a,v=min(cand)
                vals[int(i),int(j),'k']=a+str(v)
            out[ax+'_'+mode]=vals
    ref=plans(rows)
    for name,v in out.items():
        tag,mode=name.split('_')
        v.update({k:y for k,y in ref[tag+('_free' if mode=='plain' else '_joint')].items() if k[2]=='v'})
        if mode=='sort':
            error=Counter()
            for r in rows:
                k=int(r['layer']),int(r['head']),r['kv']
                if v[k][0]==r['axis']:error[k]+=float(r['mse0'])
            for side in ('k','v'):
                for a in 'ftr':
                    keys=[k for k,b in v.items() if k[2]==side and b[0]==a]
                    for k,b in zip(sorted(keys,key=lambda k:-error[k]),sorted([v[k] for k in keys],reverse=True)):v[k]=b
        if mode=='all':
            for k,x in v.items():v[k]=x[0]+'2'
    # Hold every axis fixed. Compare MSE minimization and ranking the reduction, not the starting error.
    for tag in ('auto','rot','kivi'):
        base=out[tag+'_kl']
        errors=defaultdict(Counter)
        for d in rows:
            k=int(d['layer']),int(d['head']),d['kv']
            if base[k][0]==d['axis']:
                for t in range(3):errors[k][t]+=float(d['mse'+str(t)])
        out[tag+'_axis']={k:v[0]+str(min(range(3),key=lambda i:errors[k][i])) for k,v in base.items()}
        gain=base.copy()
        for side in ('k','v'):
            for ax in 'ftr':
                group=[k for k,x in base.items() if k[2]==side and x[0]==ax]
                n2=sum(base[k][1]=='2' for k in group)
                n1=sum(base[k][1]=='1' for k in group)
                order=sorted(group,key=lambda k:errors[k][2]-min(errors[k][0],errors[k][1]))
                rem=sorted(order[n2:],key=lambda k:errors[k][1]-errors[k][0])
                for k in order[:n2]:gain[k]=ax+'2'
                for j,k in enumerate(rem):gain[k]=ax+str(int(j<n1))
        out[tag+'_gain']=gain
    return out
