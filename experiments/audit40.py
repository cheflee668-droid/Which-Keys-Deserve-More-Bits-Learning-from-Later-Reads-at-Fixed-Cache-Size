"CPU verification and paired analyses for the frozen-layout experiment."
from pathlib import Path
import numpy as np,math,csv,sys
from collections import Counter
here=Path(__file__).resolve().parent
root=Path(sys.argv[1]) if len(sys.argv)>1 else here
base=here/'measure40'
old=root/'measure37'
dest=here/'generated40'
dest.mkdir(exist_ok=True)
def read(f):
    with f.open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))
def rows(t,k):return read(base/(t+'_'+k+'.csv'))
def subset(t,**d):return [x for x in t if all(x[k]==v for k,v in d.items())]
def vec(t,k):return np.array([float(x[k]) for x in t])
def tex(s,lines):
    if not lines:return
    assert len(set(map(len,lines)))==1 and all(str(w) for line in lines for w in line)
    (dest/(s+'.tex')).write_bytes(''.join(' & '.join(map(str,line))+r'\\'+'\n' for line in lines).encode())
def write(s,x):
    if not x:return
    with (dest/(s+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(x[0]));w.writeheader();w.writerows(x)
    assert all(all(str(v) not in ('','None','nan','inf') for v in t.values()) for t in x)
models={'mini':'Qwen2.5-1.5B','q25':'Qwen2.5-7B','ll':'Llama 3-8B','q38':'Qwen3-8B','mis':'Mistral-7B'}
depth={'mini':28,'q25':28,'ll':32,'mis':32,'q38':36}
titles={'Mass':'Paired','Raw':'MSE allocation','Energy':'Energy','Weighted':'Quadratic','MSE':'Min-MSE','D64':'D64','sinkK':'First K','Joint':'Joint','Odds':'Keys','BF':'BF16'}
tests=[];scores=[]
def effects(fam,panel,method,units,ref):
    a,b=units[method],units[ref]
    m=1000
    x=m*(a-b)
    t=dict(family=fam,panel=panel,model=model,metric='joint KL (mnat/read)' if panel=='Wiki reads' else 'NLL (mnat/token)',baseline=titles[method],method=titles[ref],n=len(x),baseline_mean=a.mean(),baseline_sd=a.std(ddof=1),method_mean=b.mean(),method_sd=b.std(ddof=1),saving=x.mean(),sd=x.std(ddof=1),variance=x.var(ddof=1),wins=int((x>0).sum()),losses=int((x<0).sum()),ties=int((x==0).sum()),_x=x)
    tests.append(t);return t
def adjust():
    for fam in sorted({t['family'] for t in tests if '_x' in t}):
        rr=subset(tests,family=fam)
        n=rr[0]['n'];assert all(x['n']==n for x in rr)
        X=np.stack([t.pop('_x') for t in rr],1)
        if n==12:
            s=2*((np.arange(4096)[:,None]>>np.arange(12))&1)-1
            for t,p in zip(rr,(np.abs(s@X)>=np.abs(X.sum(0))-1e-10).mean(0)):t['p']=p
        elif n in (64,280) or (n==32 and rr[0]['panel'].endswith('UUID')):
            for t in rr:
                a,b=t['wins'],t['losses']
                t['p']=min(1.,sum(math.comb(a+b,i) for i in range(min(a,b)+1))*2/(2**(a+b)))
        else:
            rng=np.random.default_rng(40000+n)
            c=1;goal=np.abs(X.sum(0))-1e-10
            for _ in range(25):
                s=rng.integers(0,2,(4000,n),dtype=np.int8)*2-1
                c=c+(np.abs(s@X)>=goal).sum(0)
            for t,p in zip(rr,c/100001):t['p']=p
        h=0
        for j,t in enumerate(sorted(rr,key=lambda t:t['p'])):
            h=min(1.,max(h,(len(rr)-j)*t['p']))
            t.update(holm=h,family_size=len(rr))
def eff(t,sd=True):
    return '$'+(('%+.2f'%t['saving']) if abs(t['saving'])>=.005 else '0.00')+(r'\pm%.2f'%t['sd'] if sd else '')+(r'^{*}' if t['holm']<.05 else '')+'$'
def stat(y,k=3):
    return '$'+f'{y.mean():.{k}f}'+r'\pm'+f'{y.std(ddof=1):.{k}f}'+'$'
def record(panel,X):
    for j,y in X.items():
        scores.append(dict(panel=panel,model=model,method=titles[j],mean=y.mean(),sd=y.std(ddof=1),variance=y.var(ddof=1),n=len(y)))
def getx(trial,n,first):
    x={}
    for name in dict.fromkeys(r['method'] for r in trial):
        rr=subset(trial,method=name)
        assert [int(t['item']) for t in rr]==list(range(first,n+first))
        assert all(int(t['labels'])==447 for t in rr)
        sources=[t['source'] for t in rr]
        if x:assert sources==last
        last=sources
        x[name]=vec(rr,'loss')
    return x,last

import json
new=['Fisher','Exact','Flat','Shift']
titles.update(Fisher='Fisher',Exact='Exact channel',Flat='Flat',Shift='Shift')
rules=['Mass','Weighted',*new]
maps=[];details=[];fit=[];jstats=[];panels={};approx=[]
def data(t,k):return rows(t,k+'40')
def DP(C):
    N,T,W=C.shape
    assert T==128 and W==3 and np.isfinite(C).all()
    d=np.full((N,129),np.inf);d[:,0]=0
    path=[]
    for i in range(T):
        a=np.full((3,N,129),np.inf)
        for b in range(3):
            a[b,:,b:]=d[:,:129-b]+C[:,i,b,None]
        path.append(a.argmin(axis=0))
        d=a.min(axis=0)
    j=np.full(N,128);out=np.empty((N,T),dtype=int)
    for i in range(T-1,-1,-1):
        b=path[i][np.arange(N),j]
        out[:,i]=b+1;j-=b
    assert not j.any()
    return out
def audit(t):
    raw=read(root/'measure38'/(t+'_layout.csv'))
    n=depth[t];H=max(int(r['head']) for r in raw)+1
    extra=data(t,'cost')
    assert len(extra)==4*H*n
    P={};C={}
    for r in rules+['Energy','Raw']:
        fresh=r in new
        b=subset(extra if fresh else raw,rule=r)
        assert [(int(x['layer']),int(x['head'])) for x in b[::1 if fresh else 128]]==[(i,j) for i in range(n) for j in range(H)]
        if fresh:
            P[r]=np.array([list(map(int,x['bits'][1:])) for x in b])
            C[r]=np.array([json.loads(x['cost']) for x in b])
        else:
            P[r]=np.array([int(x['bits']) for x in b]).reshape(n*H,128)
            C[r]=np.stack([vec(b,k) for k in ['one','two','three']],1).reshape(n*H,128,3)
            if r=='Weighted':C[r]*=.5
        assert np.array_equal(DP(C[r]),P[r])
        assert np.all(P[r].sum(1)==256)
    assert (C['Mass']-C['Exact']).min()>=-1e-7
    # Weighted was accumulated in FP32 in the original calibration.
    assert (C['Fisher']-C['Weighted']).max()<=max(1e-5,2e-6*C['Weighted'].max())
    def cost(k,b):
        return np.take_along_axis(C[k],P[b][:,:,None]-1,axis=2).sum()
    for b in P:
        info=dict(model=model,method=titles[b],count=P[b].size,changed=int((P[b]!=P['Mass']).sum()),changed_pct=100*(P[b]!=P['Mass']).mean(),vs_quad_pct=100*(P[b]!=P['Weighted']).mean(),vs_fisher_pct=100*(P[b]!=P['Fisher']).mean(),changed_bits=int(abs(P[b]-P['Mass']).sum()//2))
        for r in rules:
            info[r+'_cost']=cost(r,b)
            info[r+'_excess_pct']=100*(cost(r,b)/cost(r,r)-1)
            assert info[r+'_excess_pct']>=-1e-9
        maps.append(info)
    for a,b in [('Mass','Exact'),('Weighted','Fisher')]:
        diff=lambda k:cost(a,k)-cost(b,k)
        left=cost(b,a)-cost(b,b)
        right=diff(b)-diff(a)
        assert -1e-8<=left<=right+1e-8
    for r in ('Flat','Shift'):
        align=lambda b:cost('Mass',b)-cost(r,b)
        assert align(r)>=align('Mass')-1e-8
    fit.append([model]+['%.2f'%(100*(P[b]!=P['Mass']).mean()) for b in ['Weighted','Fisher','Exact','Flat','Shift']]+['%.3f'%(100*(cost(r,'Mass')/cost(r,r)-1)) for r in ('Fisher','Exact')])
    print('widths',fit[-1],flush=True)
def longpanel(t):
    before=read(root/('measure39/'+t+'_tail39.csv' if t in ['mini','ll'] else 'measure38/'+t+'_tail38.csv'))
    after=data(t,'tail')
    x={}
    for method in rules:
        samples=subset(before if method=='Mass' else after,mode=method)
        samples.sort(key=lambda a:int(a['item']))
        assert [int(a['item']) for a in samples]==[*range(6),*range(12,18)]
        fingerprint=[a['sha'] for a in samples]
        assert len(set(fingerprint))==12 and all(int(a['labels'])==2048 for a in samples)
        if x:assert fingerprint==ref
        ref=fingerprint
        x[method]=vec(samples,'loss')
    return x
def jointpanel(t):
    raw=data(t,'joint')
    x={}
    for method in rules+['Energy','Raw']:
        a=subset(raw,method=method)
        assert [(int(z['layer']),int(z['item'])) for z in a]==[(i,j) for i in range(depth[t]) for j in range(24)]
        def pool(key):return vec(a,key).reshape(-1,24).mean(0)
        x[method]=pool('joint')
        if method=='Mass':
            # Approximate the KL for the joint displacement, keeping all cross terms.
            # Compare the same unrounded linear RoPE perturbation for all three.
            target=pool('linear')
            val=dict(model=model,n=len(target),joint_after_rotary_rounding=pool('joint').mean(),joint_linear=target.mean())
            for proxy in ('quad','fisher'):
                y=pool(proxy)
                val[proxy+'_mean']=y.mean()
                val[proxy+'_mae']=np.abs(target-y).mean()
                val[proxy+'_mean_error_pct']=100*(y.mean()/target.mean()-1.)
            val['segments_fisher_closer']=int((np.abs(target-pool('fisher'))<np.abs(target-pool('quad'))).sum())
            approx.append(val)
            print(t,'KL estimates',*(k+' %.4f'%(val[k]*1000) for k in ('joint_linear','quad_mean','fisher_mean','quad_mae','fisher_mae')),val['segments_fisher_closer'])
        jstats.append(dict(model=model,method=titles[method],**{k:pool(k).mean() for k in ['joint','linear','fisher','quad']}))
    return x
for t,model in models.items():
    if not (base/(t+'_cost40.csv')).exists():continue
    audit(t)
    for title,k in [('Exam','exam'),('Math','math'),('8K continuation','tail'),('Wiki reads','joint')]:
        if not (base/(t+'_'+k+'40.csv')).exists():continue
        if k in ('exam','math'):
            n,start=(128,96) if k=='exam' else (96,0)
            old,source=getx(read(root/'measure38'/(t+('_held38.csv' if k=='exam' else '_math38.csv'))),n,start)
            xx,source1=getx(data(t,k),n,start)
            assert source==source1 and set(xx)==set(new)
            x={r:old[r] for r in rules[:2]};x.update(xx)
        else:
            x=longpanel(t) if k=='tail' else jointpanel(t)
        assert all(np.isfinite(w).all() for w in x.values())
        record(title,x)
        comp=[(b,'Mass') for b in new]+[('Weighted','Fisher'),('Exact','Fisher')]
        if k in ('tail','joint'):comp.append(('Weighted','Mass'))
        panels[model,title]={}
        for b,r in comp:
            panels[model,title][b,r]=effects('Objective '+title,title,b,x,r)
        print(t,title,*(b+' %+.3f'%(1000*(x[b]-x['Mass']).mean()) for b in x if b!='Mass'),flush=True)
if len(panels)!=20:
    print('Partial audit only',len(panels));sys.exit(0)
adjust()
assert len(tests)==130
earlier=read(root/'generated39'/'tests39.csv')
joined=earlier+tests
assert len(joined)==494
h=0.
for i,a in enumerate(sorted(joined,key=lambda x:float(x['p']))):
    h=min(1.,max(h,(len(joined)-i)*float(a['p'])))
    a.update(holm_all=h,all_count=len(joined))
assert all(float(a['holm'])<=float(a['holm_all'])+1.e-10 for a in joined)
for title in ['Exam','Math','8K continuation','Wiki reads']:
    for m in models.values():
        row=panels[m,title]
        details.append([{'8K continuation':'8K','Wiki reads':'Read'}.get(title,title),m]+[eff(row[b,'Mass']) for b in new])
        print(title,m,' '.join(str(b)+'/'+str(r)+' '+('%.3g'%t['holm']) for (b,r),t in row.items() if t['holm']<.05))
tex('widths40',fit)
tex('effects40',details)
ef=dest/'effects40.tex'
lines=ef.read_text(encoding='utf8').splitlines()
ef.write_bytes((''.join((r'\addlinespace[2pt]'+'\n' if j in [5,10,15] else '')+line+'\n' for j,line in enumerate(lines))).encode('utf8'))
tex('jointrows40',[[m]+['%.2f'%(1000*next(a['joint'] for a in jstats if a['model']==m and a['method']==titles[r])) for r in ['Raw','Energy','Flat','Shift','Weighted','Fisher','Exact','Mass']] for m in models.values()])
for m in models.values():
    for title,prior in [('Exam','Exam new'),('Math','Math')]:
        before=next(x for x in earlier if x['model']==m and x['panel']==prior and x['baseline']=='Quadratic')
        after=panels[m,title]['Weighted','Fisher']
        assert abs(float(before['baseline_mean'])-after['baseline_mean'])<1e-12
        assert abs(float(before['method_mean'])-panels[m,title]['Fisher','Mass']['method_mean'])<1e-12
write('tests40',joined);write('jointapprox40',approx)
write('maps40',maps);write('joint40',jstats);write('scores40',scores)
print('All 494 comparisons verified.')
