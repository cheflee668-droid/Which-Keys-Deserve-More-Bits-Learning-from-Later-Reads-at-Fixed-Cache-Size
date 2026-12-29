
"CPU verification and paired analyses for the frozen-layout experiment."
from pathlib import Path
import numpy as np,math,csv,sys
from collections import Counter
here=Path(__file__).resolve().parent
root=Path(sys.argv[1]) if len(sys.argv)>1 else here
base=here/'measure38'
old=root/'measure37'
dest=here/'generated38'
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
def effects(fam,panel,method,units,natural=False):
    a,b=units[method],units['Mass']
    m=100 if natural else 1000
    x=m*((b-a) if natural else (a-b))
    t=dict(family=fam,panel=panel,model=model,metric='accuracy (pp)' if natural else 'NLL (mnat/token)',baseline=titles[method],method='Paired',n=len(x),baseline_mean=a.mean(),baseline_sd=a.std(ddof=1),method_mean=b.mean(),method_sd=b.std(ddof=1),saving=x.mean(),sd=x.std(ddof=1),variance=x.var(ddof=1),wins=int((x>0).sum()),losses=int((x<0).sum()),ties=int((x==0).sum()),_x=x)
    tests.append(t);return t
def adjust():
    for fam in sorted({t['family'] for t in tests if '_x' in t}):
        rr=subset(tests,family=fam)
        n=rr[0]['n'];assert all(x['n']==n for x in rr)
        X=np.stack([t.pop('_x') for t in rr],1)
        if n==12:
            s=2*((np.arange(4096)[:,None]>>np.arange(12))&1)-1
            for t,p in zip(rr,(np.abs(s@X)>=np.abs(X.sum(0))-1e-10).mean(0)):t['p']=p
        elif n in (64,280):
            for t in rr:
                a,b=t['wins'],t['losses']
                t['p']=min(1.,sum(math.comb(a+b,i) for i in range(min(a,b)+1))*2/(2**(a+b)))
        else:
            rng=np.random.default_rng(38100+n)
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
    return '$'+('%+.2f'%t['saving'])+(r'\pm%.2f'%t['sd'] if sd else '')+(r'^{*}' if t['holm']<.05 else '')+'$'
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
def qids(a):
    nums=[x for s in a for x in s[4:].split('_')]
    assert len(nums)==len(set(nums))
    return set(nums)
pairs=read(root/'generated32'/'pairs32.csv')
excluded=read(root/'results'/'pro10_sample.csv')
assert len({x['row'] for x in excluded})==len({x['item'] for x in excluded})==1120
summary={};extra={};layout=[];valid=[]
for tag,model in models.items():
    x,source=getx(rows(tag,'held38'),128,96)
    a=read(old/'mis_Exam_loss.csv') if tag=='mis' else subset(pairs,panel='Exam',model=model)
    if tag=='mis':a=subset(a,method='sinkK')
    assert not qids(source)&{t['row'] for t in excluded}
    if tag in ['mis','q25','q38']:
        assert {r['item'] for r in read(old/(tag+'_accuracy.csv'))}<={t['item'] for t in excluded}
    assert not qids(source)&qids([t['source'] for t in a])
    assert set(x)=={'sinkK','Raw','Energy','Weighted','Mass','D64','MSE'}
    record('Exam new',x)
    summary[model]=x,{k:effects('Exam '+('allocation' if k in ('Raw','Energy','Weighted') else 'cache'),'Exam new',k,x) for k in ['sinkK','MSE','D64','Raw','Energy','Weighted']}
    if (base/(tag+'_math38.csv')).exists():
        y,newsrc=getx(rows(tag,'math38'),96,0)
        if tag=='mis':
            prev,src=getx(read(old/'mis_Math_loss.csv'),96,0)
            y.update(prev)
        else:
            a=subset(pairs,panel='Math',model=model)
            src=[t['source'] for t in a]
            for key in ('sinkK','MSE','Odds','Joint','D64'):y[key]=vec(a,key)
        assert newsrc==src
        record('Math',y)
        extra[model]=y,{k:effects('Math','Math',k,y) for k in ['sinkK','MSE','Raw','Energy','Weighted','D64','Odds','Joint']}
    trial=rows(tag,'grid38')
    if (base/(tag+'_pilot38.csv')).exists():trial+=rows(tag,'pilot38')
    for key in dict.fromkeys(r['method'] for r in trial):
        q=vec(subset(trial,method=key),'loss')
        assert len(q)==32
        valid.append(dict(model=model,code=key,n=32,mean=q.mean(),sd=q.std(ddof=1)))
adjust()
primary=[];controls=[];absolute=[];mathlines=[]
for model,(X,T) in summary.items():
    order=['sinkK','MSE','D64','Raw','Energy','Weighted']
    primary.append([model,stat(X['Mass'],4)]+[eff(T[k],k in ['sinkK','Raw']) for k in order])
    print(model,' '.join('%s=%.2f/%.5f'%(k,T[k]['saving'],T[k]['holm']) for k in order))
    for name,panels in [('Exam',summary),('Math',extra)]:
        if model not in panels:continue
        Y,U=panels[model]
        absolute.append([name,model]+[stat(Y[k]) for k in order+['Mass']])
        controls.append([name,model]+[eff(U[k]) for k in order])
        if name=='Math':mathlines.append([model]+[stat(Y[k]) for k in ['Odds','Joint','Mass']]+[eff(U[k]) for k in ['Odds','Joint']])
tex('main38',primary);tex('abs38',absolute);tex('diff38',controls);tex('mathpanel38',mathlines)
write('screen38',valid)


def single(stem,lines):
    (dest/(stem+'.tex')).write_bytes(('\n'.join(lines)+'\n').encode())
sub=[x for x in read(root/'generated37'/'sensitivity37.csv') if x['protected']=='4']
single('scatter38',[r'\lossdot{%.6f}{%.6f}'%(float(t['mse_saving']),float(t['NLL'])) for t in sub])
single('gains38',[r'\gainpoint{%.2f}{%s}{%.6f}'%(2.57-.56*i,m,summary[m][1]['sinkK']['saving']) for i,m in enumerate(summary)])
titles.update(D32='D32',D32fixed='D32 fixed',Outer='binary extrema',Shrink='contracted',Clone='same calibration')
gaprows=[];fair=[];layout=[];rows0=[]
for tag,model in models.items():
    X,T=summary[model]
    source=[x['source'] for x in subset(rows(tag,'held38'),method='Mass')]
    q=rows(tag,'layout')
    bits={r:vec(subset(q,rule=r),'bits').astype(int).reshape(-1,128) for r in ['Mass','Weighted','Raw','Energy']}
    a=bits['Mass'];assert len(a)%depth[tag]==0
    H=len(a)//depth[tag]
    for name,b in bits.items():
        assert (b.sum(1)==256).all()
        data=subset(q,rule=name)
        cost=np.stack([vec(data,c) for c in ['one','two','three']],1).reshape(-1,128,3)
        if name=='Weighted':
            byplan={k:np.take_along_axis(cost,(p-1)[:,:,None],2).sum((1,2)) for k,p in bits.items()}
            basecost=byplan['Weighted']
            assert basecost.min()>0
            delta=byplan['Energy']-basecost
            assert delta.min()>-1e-8
            keep=np.arange(len(delta))!=delta.argmax()
            gaprows.append(dict(model=model,excess=100*delta.sum()/basecost.sum(),median=100*np.median(delta/basecost),largest_share=100*delta.max()/delta.sum(),removed=100*delta[keep].sum()/basecost[keep].sum(),exam=T['Energy']['saving'],math=extra[model][1]['Energy']['saving']))
        F=np.full((len(a),129),np.inf);F[:,0]=0.
        for j in range(128):
            F=np.minimum.reduce([np.pad(F,((0,0),(k,0)),constant_values=np.inf)[:,:129]+cost[:,j,k,None] for k in range(3)])
        assert np.allclose(F[:,-1],np.take_along_axis(cost,(b-1)[:,:,None],2).sum((1,2)),rtol=1.e-10)
        for row in b:
            one=np.nonzero(row==1)[0];three=np.nonzero(row==3)[0]
            assert len(one)==len(three)
            link=np.arange(128);link[one]=three;link[three]=128+one
            assert ((link[link%128]%128)==np.arange(128)).all()
            assert (np.where(link>=128,3,np.where(link==np.arange(128),2,1))==row).all()
        layout.append(dict(model=model,rule=name,heads=len(a),active=int((b==3).sum()),share=float(100*(b==3).mean()),change=float(100*(b!=a).mean()),map_bytes=a.size))
    if not (base/(tag+'_same38.csv')).exists():continue
    Y,src=getx(rows(tag,'same38'),128,96);assert src==source
    same=vec(rows(tag,'same'),'bits').reshape(-1,128)
    assert (same.sum(1)==256).all()
    F={k:effects('same data','Exam new',k,Y) for k in ['D32','D32fixed']}
    Y['Clone']=Y['Mass'];Y['Mass']=X['Mass']
    rr=effects('same data','Exam new','Clone',Y)
    fair.append((model,same,a,Y,F,rr))
    if not (base/(tag+'_ablate38.csv')).exists():continue
    Z,src=getx(rows(tag,'ablate38'),128,96);assert src==source
    Z['Mass']=X['Mass']
    G={k:effects('grid intervention','Exam new',k,Z) for k in ['Outer','Shrink']}
    rows0.append((model,G))
adjust()
write('maps38',layout);write('gap38',gaprows)
tex('same38',[[m,stat(Y['D32']),stat(Y['D32fixed']),stat(Y['Clone']),eff(F['D32']),eff(F['D32fixed']),eff(rr)] for m,same,a,Y,F,rr in fair])
tex('shape38',[[m]+[f"{t['share']:.1f}" for t in subset(layout,model=m,rule='Mass')]+[f"{subset(layout,model=m,rule=k)[0]['change']:.2f}" for k in ['Raw','Energy','Weighted']]+[eff(F[k]) for k in ['Outer','Shrink']] for m,F in rows0])
for m,g0 in rows0:print(m,'grid',[eff(t) for t in g0.values()])


direct=[];cols=['BF','sinkK','MSE','Odds','Joint','D64','Raw','Energy','Weighted','Mass']
for task in ('Choice','Color'):
    for tag in ['q25','q38','mis']:
        model=models[tag]
        C=task=='Choice'
        code='choice38' if C else 'recall38'
        if not (base/(tag+'_'+code+'.csv')).exists():continue
        if not C and not (base/(tag+'_ranks38.csv')).exists():continue
        X={};sums=[]
        for name in cols:
            if not C and name in ['Raw','MSE']:trial=rows(tag,'ranks38')
            elif name in cols[6:]:trial=rows(tag,code)
            else:trial=read(old/(tag+('_accuracy.csv' if C else '_causal.csv')))
            col='method' if C else 'mode'
            key=({'BF':'ref'} if C else {'sinkK':'First','Odds':'Keys'}).get(name,name)
            trial=subset(trial,**{col:key})
            trial.sort(key=lambda t:int(t['item']) if C else (int(t['doc']),int(t['bin'])))
            ident=[tuple(t[j] for j in (['item','source','length','answer'] if C else ['doc','sha','bin','depth','answer'])) for t in trial]
            if X:assert src==ident
            src=ident
            assert len(ident)==len(set(ident))==(280 if C else 384)
            y=vec(trial,'match' if C else 'correct')
            sums.append(int(y.sum()))
            if not C:assert np.array_equal(vec(trial,'doc'),np.repeat(np.arange(24),16)) or len(set(vec(trial,'doc')))==24 and (np.diff(vec(trial,'doc').reshape(24,16),axis=1)==0).all()
            X[name]=y if C else y.reshape(24,16).mean(1)
        record(task,X)
        T={k:effects(task,task,k,X,True) for k in cols[1:-1]}
        direct.append((task,model,sums,T))
adjust()
tex('direct38',[[t,m]+s+[eff(u['sinkK']),eff(u['D64'])] for t,m,s,u in direct])
model=models['mini']
X={};full=rows('mini','gsm38')
for k in ['BF','sinkK','Raw','Mass']:
    s=subset(full,method='First' if k=='sinkK' else k)
    assert list(map(int,vec(s,'item')))==list(range(64))
    if X:assert ans==[t['answer'] for t in s]
    ans=[t['answer'] for t in s]
    X[k]=vec(s,'correct')
record('GSM initial',X)
if (base/'mini_checked38.csv').exists():
    ext=rows('mini','checked38')
    assert len(ext)==2
    for t in ext:
        ref=subset(full,method='First',item=t['item'])[0]
        assert t['prefix']==ref['digest'] and t['answer']==ref['answer'] and ref['eos']=='0'
        assert t['eos']=='1' or t['tokens']=='32768'
        X['sinkK'][int(t['item'])]=int(t['correct'])
    record('GSM extended',X)
for k in ['sinkK','Raw','BF']:effects('GSM','GSM','%s'%k,X,True)


timings=[];ledger=[];writelines=[];dlogs=[]
for tag in ['mini','q25']:
    rtime=rows(tag,'time38')
    for m0 in ['First','Mass','MSE','Odds','Joint','D64']:
        a=subset(rtime,mode=m0)
        assert len(a)==12 and not vec(a,'err').any() and not vec(a,'mismatch').any()
        y=vec(a,'per_us')
        info={k:int(vec(a,k).max()) for k in ['bytes','peak','querybytes','link']}
        assert m0=='D64' or info['bytes']==(10240 if tag=='mini' else 20480)
        name=titles['sinkK' if m0=='First' else m0]
        timings.append(dict(model=models[tag],rule=name,**info,mean_us=y.mean(),sd_us=y.std(ddof=1)))
        vals=[name,str(info['bytes']//1024),str(info['link']),str(info['querybytes']//1024),'%.3f'%(info['peak']/1048576),stat(y,2)]
        writelines.append([models[tag],name,str(info['bytes'])]+vals[2:])
        if tag!='mini' or m0 not in ['First','Mass','Joint']:continue
        ledger.append(vals)
        for b in (1,4):
            trial=subset(rows('mini','decode'+str(b)),method='sinkK' if m0=='First' else m0)
            speed=vec(trial,'throughput')
            assert len(speed)==5 and np.allclose(speed*vec(trial,'elapsed'),64*b)
            ledger[-1].append(stat(speed,2))
for b in (1,4):
    for k in ['ref','sinkK','Mass','Joint']:
        trial=subset(rows('mini','decode'+str(b)),method=k)
        speed=vec(trial,'throughput')
        dlogs.append(dict(method=titles.get(k,'BF16'),batch=b,mean=speed.mean(),sd=speed.std(ddof=1),maxcheck=vec(trial,'check').max()))
tex('device38',ledger);tex('writesdata38',writelines)
write('systems38',timings);write('speeds38',dlogs)


long=[]
for tag in ['q25','q38','mis']:
    if not (base/(tag+'_tail38.csv')).exists():continue
    model=models[tag]
    block=rows(tag,'tail38');units={}
    for r in ['Mass','First','Raw','D64']:
        sub=subset(block,mode=r)
        if units:assert src==[a['sha'] for a in sub]
        src=[a['sha'] for a in sub]
        assert len(set(src))==12 and all(t['labels']=='2048' for t in sub)
        units['sinkK' if r=='First' else r]=vec(sub,'loss')
    record('Long',units)
    t=[effects('Long','Long',k,units) for k in ['sinkK','Raw','D64']]
    long.append((model,units,t))
adjust()
tex('long38',[[m]+[stat(x[k]) for k in ['sinkK','Raw','D64','Mass']]+[eff(p) for p in t] for m,x,t in long])


titles.update(Rank='MSE rank',Matched='MSE rank matched')
ranking=[]
for tag,model in models.items():
    if not (base/(tag+'_order38.csv')).exists():continue
    X,src=getx(rows(tag,'order38'),128,96)
    assert src==[r['source'] for r in subset(rows(tag,'held38'),method='Mass')]
    X['Mass']=summary[model][0]['Mass']
    t=[effects('rank','Exam new',k,X) for k in ['Rank','Matched']]
    record('Rank controls',X)
    ranking.append((model,X,t))
adjust()
tex('ranking38',[[m]+[stat(x[k],4) for k in ['Rank','Matched','Mass']]+[eff(p) for p in t] for m,x,t in ranking])

adjust()
pmax=0.
for i,t in enumerate(sorted(tests,key=lambda a:a['p'])):
    pmax=min(1.,max(pmax,t['p']*(len(tests)-i)))
    t.update(holm_all=pmax,all_count=len(tests))
if len(tests)==165:
    assert len(ranking)==len(fair)==len(rows0)==len(extra)==5
    assert len(direct)==6 and len(long)==3
    for row in tests:assert row['holm_all']>=row['holm']-1e-10
    for panel in ['Exam new','Math','Color','Long','Choice']:
        print(panel,'global',Counter(t['baseline'] for t in tests if t['panel']==panel and t['holm_all']<.05))

adjust()
write('tests38',tests);write('scores38',scores)
