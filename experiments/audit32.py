"""Recompute every added comparison from the decoder records."""
from pathlib import Path
import sys,csv,math,numpy as np
root=Path(__file__).resolve().parent
if len(sys.argv)>1:root,src,out=map(Path,sys.argv[1:4])
else:src,out=root/'measure32',root/'generated32'
out.mkdir(exist_ok=True)
preview='--preview' in sys.argv
def read(x):
    with x.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def get(k):return read(src/(k+'.csv'))
def old(k):return read(root/'generated31'/(k+'31.csv'))
def table(name,rows):
    assert rows and len(set(len(x) for x in rows))==1
    assert all(str(t).strip() not in ('','--','nan','None') for row in rows for t in row)
    (out/(name+'32.tex')).write_text(''.join(' & '.join(map(str,x))+r'\\'+'\n' for x in rows),encoding='utf8')
def save(name,rows):
    with (out/(name+'32.csv')).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def select(a,**kw):return [r for r in a if all(r[k]==v for k,v in kw.items())]
def vec(a,k):return np.array([float(t[k]) for t in a])
def sd(x):return '$'+f'{x.mean():+.2f}'+r'\pm'+f'{x.std(ddof=1):.2f}'+'$'
def pv(t):return f'{t:.4f}' if t>=.0001 else '$<0.0001$'
def mean(x):return f'{x.mean():.5f}'
def adjust(a,k='p',out='holm'):
    h=0.
    for j,t in enumerate(sorted(a,key=lambda x:x[k])):
        h=max(h,min(1.,(len(a)-j)*t[k]));t[out]=h
def differences(panel,m,x,d):
    n=len(d)
    rng=np.random.default_rng(n+320614)
    if n==12:
        ix=np.concatenate([rng.integers(v,v+6,(20000,6)) for v in [0,6]],1)
    else:ix=rng.integers(0,n,(20000,n))
    lo,hi=np.percentile(d[ix].mean(1),[2.5,97.5])
    w=int((d>0).sum());l=int((d<0).sum());s=w+l
    sig=min(1.,2*sum(math.comb(s,r) for r in range(min(w,l)+1))/2**s)
    return dict(panel=panel,model=m,baseline=x,units=n,gain=d.mean(),sd=d.std(ddof=1),win=w,loss=l,p=sig,low=lo,high=hi)
def flip(X):
    n=len(X)
    if n==12:
        signs=1.-2*((np.arange(4096)[:,None]>>np.arange(12))&1)
        return (np.abs(signs@X)>=np.abs(X.sum(0))-1.e-10).mean(0)
    rng=np.random.default_rng(32093+n)
    obs=np.abs(X.sum(0))
    wins=0
    for _ in range(25):
        signs=rng.integers(0,2,(4000,n),dtype=np.int8)*2-1
        wins=wins+(np.abs(signs@X)>=obs-1.e-10).sum(0)
    return (1+wins)/100001
models={'mini':'Qwen2.5-1.5B','q25':'Qwen2.5-7B','ll':'Llama 3-8B','q38':'Qwen3-8B'}
panels={'text':'Original','story':'Stories','math':'Math','exam':'Exam'}
targets=['sinkK','sinkKV','Rank','vRank','D64']
control=['Odds','MSE','vOnly','F']
methods=['ref','F','sinkK','sinkKV','Rank','MSE','Odds','vRank','vOnly','D64','Joint']
raw=[];ab=[];outcomes=[];contrasts=[];main=[];detail=[];paired=[];caps=[];oldpan=old('sweep');retain=old('rates')
for ds,panel in panels.items():
    rows=[]
    for tag,m in models.items():
        f=src/(tag+'_'+ds+'3221_text.csv')
        f2=src/(tag+'_'+ds+'V3221_text.csv')
        if preview and (not f.exists() or (ds!='exam' and not f2.exists())):continue
        a=read(f)
        if ds!='exam':a+=read(f2)
        n={'text':12,'story':128,'math':96,'exam':96}[ds]
        repeat=2 if ds=='text' else 1
        if preview and not len(select(a,method='vOnly'))==n*repeat:continue
        z={};master=None
        for name in sorted(set(t['method'] for t in a)):
            b=sorted(select(a,method=name),key=lambda t:(int(t['item']),int(t['seg'])))
            keys=[(int(t['item']),int(t['seg']),t['source']) for t in b]
            if master is None:master=keys
            assert keys==master and len(set(keys))==n*repeat and len(b)==n*repeat
            assert all(int(r['labels'])==int(r['length'])-65 for r in b)
            assert {int(t['length']) for t in b}=={{'story':192,'text':2048,'math':512,'exam':512}[ds]}
            z[name]=vec(b,'loss').reshape(-1,repeat).mean(1)
        if ds=='text':
            assert [(i,j) for i,j,s in master]==[(i,j) for i in range(12) for j in range(2)]
            for dst,field in [('F','F'),('ref','BF16'),('D64','D64')]:
                z[dst]=vec(select(oldpan,model=m),field)
            if tag in ['q25','ll']:
                for dst in ['sinkK','sinkKV']:z[dst]=vec(select(retain,model=m),dst)
        if ds=='story':
            assert not set(k[0] for k in master).intersection(int(t['story']) for t in select(old('story'),model=m))
        if ds=='exam':
            ids=[int(i) for _,_,v in master for i in v[4:].split('_')]
            assert len(ids)==len(set(ids))
        if ds=='math':
            spans=[tuple(map(int,s[4:].split('_'))) for _,_,s in master]
            assert all(p[1]+1==v[0] for p,v in zip(spans,spans[1:]))
        if preview and set(methods)-set(z):continue
        assert not set(methods)-set(z),(panel,m,z.keys())
        for i in range(n):raw.append(dict(panel=panel,model=m,item=master[i*repeat][0],source=master[i*repeat][2],**{k:z[k][i] for k in methods}))
        if 'GainRank' in z:ab.append(dict(**differences(panel,m,'GainRank',1000*(z['GainRank']-z['Odds']))))
        detail.append([panel,m,*[mean(z[k]) for k in ('ref','F','sinkK','sinkKV','Rank','MSE','D64','Joint')]])
        paired.append([panel,m,*[mean(z[k]) for k in ('Odds','vRank','vOnly')],*[sd(1000*(z[k]-z['Joint'])) for k in ('Odds','vOnly','vRank')]])
        diff=np.stack([1000*(z[k]-z['Joint']) for k in targets+control],1)
        ps=flip(diff)
        for j,k in enumerate(targets+control):
            rec=differences(panel,m,k,diff[:,j]);rec['flip']=ps[j];rec['family']='comparison' if k in targets else 'decomposition';contrasts.append(rec)
        rows.append((m,z,diff))
    for family in ['comparison','decomposition']:
        group=select(contrasts,panel=panel,family=family)
        adjust(group);adjust(group,'flip','holm_flip')
    for m,z,diff in rows:
        entry=[panel,m,mean(z['Joint'])]
        for j,k in enumerate(targets):
            rec=select(contrasts,panel=panel,model=m,baseline=k)[0]
            entry.append(sd(diff[:,j])[:-1]+('^{*}$' if rec['holm_flip']<.05 else '$'))
            if ds=='exam':
                caps.append([m,{'sinkK':'First K','sinkKV':'First KV','Rank':'K-error','vRank':'V-error','D64':'D64'}[k],sd(diff[:,j]),f"$[{rec['low']:+.2f}, {rec['high']:+.2f}]$",rec['win'],pv(rec['holm_flip']),pv(rec['holm'])])
        outcomes.append(entry)
        if ds in ('math','exam'):main.append(entry)
        assert all(np.isfinite(z[k]).all() for k in methods)
if not preview:
    assert len(raw)==4*(12+128+96+96) and len(contrasts)==144
    save('pairs',raw);save('effects',contrasts);save('quota',ab)
    table('main',main);table('scores',detail);table('effects',paired);table('interval',caps);table('outcomes',outcomes[:8])

if preview:sys.exit(0)
def sv(x):return f'${x.mean():.2f}'+r'\pm'+f'{x.std(ddof=1):.2f}$'
def cell(s):return f'{s:.2f}'
tickets=[];test=[];moves=[];traces=[];times=[];runs=[];perf=[];brief=[]
for tag,m in models.items():
    if tag in ('q25','q38'):
        orig=select(old('retrieval'),model=tag)
        add=get(tag+'_needle32')+get(tag+'_joint32')
        order=lambda a:sorted(a,key=lambda t:(int(t['doc']),int(t['bin'])))
        ref=order(select(orig,mode='F'))
        nxt=order(select(add,mode='F'))
        assert len(ref)==len(nxt)==96
        for u,v in zip(ref,nxt):
            assert all(u[k]==v[k] for k in ('answer','sha','depth','greedy','correct','pred'))
            assert abs(float(u['nll'])-float(v['nll']))<2.e-4
        for name in ['BF','F','sinkK','Rank','MSE','Odds','Joint','vOnly','vRank','D64']:
            z=order(select(orig if name in ['BF','D64'] else add,mode=name))
            assert len(z)==96 and all(all(x[k]==y[k] for k in ('sha','depth','answer','doc','bin')) for x,y in zip(z,ref))
            acc=vec(z,'correct')
            tickets.append(dict(model=m,method=name,hits=int(acc.sum()),choice=int((vec(z,'pred')==vec(z,'answer')).sum()),nll=vec(z,'nll').mean(),tail=vec(z,'tail').mean()))
        for name in ('Odds','Joint'):
            for base in ('sinkK','Rank','MSE','vRank','D64'):
                y=vec(order(select(add,mode=name)),'correct')
                x=vec(order(select(orig if base=='D64' else add,mode=base)),'correct')
                diff=(y-x).reshape(12,8).mean(1)*100
                t=differences(name,m,base,diff)
                t['fixed']=int((y>x).sum());t['lost']=int((y<x).sum())
                t['flip']=float(flip(diff[:,None])[0])
                test.append(t)
    z=get(tag+'_future32')
    assert len(z)==8*{'mini':28,'q25':28,'ll':32,'q38':36}[tag]
    assert len(set((t['layer'],t['item']) for t in z))==len(z)
    assert np.all(vec(z,'oddsproxy')<=vec(z,'anchorproxy')+.0001)
    vals={k:vec(z,k).mean() for k in z[0] if k not in ['layer','item']}
    traces.append([m,*[cell(vals[k]*100) for k in ['rate','mserate','high','low']],*[cell(vals[a+b]) for b in ['proxy','future'] for a in ['anchor','rank','mse','odds']]])
    print('proxy',traces[-1])
    pack=get(tag+'_write32')
    sort=lambda d:sorted(d,key=lambda x:int(x['index']))
    base=vec(sort(select(pack,mode='sinkK')),'per_us')
    times.append([m])
    for nm in ('MSE','Odds','vRank','Joint','D64'):
        g0=sort(select(pack,mode=nm))
        assert len(g0)==len(base)==10
        if nm!='D64':assert all(int(x['bytes'])==5120*{'mini':2,'q25':4,'ll':8,'q38':8}[tag] for x in g0)
        result=vec(g0,'per_us')/base
        times[-1].append(sv(result))
        perf.append(dict(model=m,batch=1,scope='write',method=nm,ratio=result.mean(),sd=result.std(ddof=1)))
    if tag not in ('q25','mini'):continue
    for b in ([1,4] if tag=='mini' else [1]):
        r=get(f'{tag}_run{b}_time32')
        assert len(r)==36 and all(float(x['check'])<.04 and int(x['end'])==8192 for x in r)
        def tput(nm):
            a=sorted(select(r,method=nm),key=lambda t:int(t['repeat']))
            assert [int(t['repeat']) for t in a]==list(range(6))
            assert np.allclose(vec(a,'elapsed')*vec(a,'throughput'),64*b)
            return vec(a,'throughput')
        base=tput('sinkK')
        y=[m,b]
        for s in ['ref','MSE','Odds','vRank','Joint']:
            gain=100*(tput(s)/base-1)
            y.append(sd(gain))
            perf.append(dict(model=m,batch=b,scope='decode',method=s,ratio=1+gain.mean()/100,sd=gain.std(ddof=1)/100))
        y.append(f"{vec(r,'check').max():.4f}")
        runs.append(y)
        print('decode',y)
adjust(test);adjust(test,'flip','holm_flip')
for t in tickets:
    m=t['model']
    if t['method']=='BF':
        u=select(tickets,model=m)
        for metric in ('hits','choice','nll','tail'):
            brief.append([m,{'hits':'Greedy','choice':'Choice','nll':'Answer','tail':'Tail'}[metric],*[x[metric] if metric in ['hits','choice'] else f"{x[metric]:.3f}" for x in u]])
for t in test:
    moves.append([t['model'],'Keys' if t['panel']=='Odds' else 'Joint',{'sinkK':'First K','Rank':'K-error','MSE':'Min-MSE','vRank':'V-error','D64':'D64'}[t['baseline']],t['fixed'],t['lost'],'$'+f"{t['gain']:+.2f}"+r'\pm'+f"{t['sd']:.2f}$",f"{t['holm_flip']:.4f}"])
print('retrieval',brief[0],brief[4],[(t['model'],t['panel'],t['baseline'],t['holm_flip']) for t in test if t['holm_flip']<.05])
print('pack',times)
table('speed',runs);table('cost',times);table('trace',traces);table('recall',brief);table('moves',moves)
save('ticket',tickets);save('movetest',test);save('timing',perf)
assert (3*4+54*2+7)*128+64*2+64*8*8==20480
assert 2*8+6+12+63*2==160==2*(2*8+32*2)
assert sum(1 for _ in src.glob('*.csv'))==43
print('Verified all new comparisons.')

if not preview:
    rows=[];clear=[]
    for panel in panels.values():
        entries=[]
        for name in models.values():
            sample=select(raw,model=name,panel=panel)
            baselines=['sinkK','Rank','MSE','vOnly']
            chosen=['Odds','Odds','Odds','Joint']
            changes=np.stack([1000*(vec(sample,s)-vec(sample,v)) for s,v in zip(baselines,chosen)],axis=1)
            pvalue=flip(changes)
            target=[panel,name]
            for j,(base,mode) in enumerate(zip(baselines,chosen)):
                entry=differences(panel,name,base,changes[:,j])
                entry['writer']=mode
                entry['flip']=pvalue[j]
                entries.append(entry)
                target.append(sd(changes[:,j]))
            rows.append(target)
        adjust(entries);adjust(entries,'flip','holm_flip')
        clear.extend(entries)
        for row in rows[-4:]:
            for j,t in enumerate(select(entries,model=row[1])):
                if t['holm_flip']<.05:row[j+2]=row[j+2][:-1]+'^{*}$'
    table('controlled',rows);save('controlled',clear)
    assert not {int(i) for r in raw if r['panel']=='Exam' for i in r['source'][4:].split('_')}.intersection(int(r['row']) for r in read(root/'results'/'pro10_sample.csv'))

    diagnostics=[]
    for tag,name in models.items():
        data=sorted(get(tag+'_future32'),key=lambda t:(int(t['layer']),int(t['item'])))
        size=len(data)//8
        assert [(int(t['layer']),int(t['item'])) for t in data]==[(i,j) for i in range(size) for j in range(8)]
        def group(col):return vec(data,col).reshape(size,8)
        for base in ('anchor','mse','rank'):
            a=group(base+'proxy')-group('oddsproxy')
            b=group(base+'future')-group('oddsfuture')
            layer=b.mean(1)
            diagnostics.append(dict(model=name,baseline=base,layers=size,mean_probe=a.mean(),mean_future=b.mean(),
                                    sd_sequences=b.mean(0).std(ddof=1),positive_sequences=int((b.mean(0)>0).sum()),
                                    positive_layers=int((layer>0).sum()),best_layer=int(layer.argmax()),without_best=np.delete(layer,layer.argmax()).mean(),
                                    min_layer=layer.min(),median_layer=np.median(layer),max_layer=layer.max()))
    save('transfer',diagnostics)
    assert sum(t['positive_layers'] for t in diagnostics if t['baseline']=='anchor')==124
    assert sum(t['positive_layers'] for t in diagnostics if t['baseline']=='mse')==110
    rawtime=[]
    for tag in ('mini','q25'):
        for n in ([1,4] if tag=='mini' else [1]):
            rows=get(f'{tag}_run{n}_time32')
            for nm in ('sinkK','Joint','Odds','MSE','vRank','ref'):
                t=vec(select(rows,method=nm),'throughput')
                rawtime.append(dict(model=models[tag],batch=n,method=nm,mean_tps=t.mean(),sd_tps=t.std(ddof=1)))
    save('absolute',rawtime)
    print('Verified transfer by layer and decoder throughput.')
