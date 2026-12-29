"CPU verification and paired analyses for the frozen-layout experiment."
from pathlib import Path
import numpy as np,math,csv,sys
from collections import Counter
here=Path(__file__).resolve().parent
root=Path(sys.argv[1]) if len(sys.argv)>1 else here
base=here/'measure39'
old=root/'measure37'
dest=here/'generated39'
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
        elif n in (64,280) or (n==32 and rr[0]['panel'].endswith('UUID')):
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

titles.update(Axis='Axis',Pivot4='Pivot4',Sparse='Sparse',KIVI='KIVI',HQQ='HQQ')
def prev(t,k):return read(root/'measure38'/f'{t}_{k}38.csv')
def data(t,k):return rows(t,k+'39')
prior=read(root/'generated38'/'tests38.csv')
def provision(t,k):return (base/f'{t}_{k}39.csv').exists()
def mergeeq(xs,y):
    for k,v in y.items():
        assert k not in xs,k
        xs[k]=v
def combine(t,k):
    raw=data(t,k) if provision(t,k) else []
    for q in ('k','h'):
        if provision(t,q+k):raw+=data(t,q+k)
    return raw
recovery=[];absrows=[];short={};primary=[];ext=[];longtab=[];exttests=[];direct=[];spans=[];ruler=[]
calibration=[];domain=[];transfer=[]
extcodes=['KIVI','HQQ','Sparse','Axis','Pivot4']
pairs=read(root/'generated32'/'pairs32.csv')
def frac(panel,x):
    a=x['sinkK'];b=x['BF'];c=x['Mass']
    frac=(a.mean()-c.mean())/(a.mean()-b.mean())*100
    recovery.append(dict(panel=panel,model=model,n=len(a),bf16=b.mean(),first=a.mean(),paired=c.mean(),baseline_gap_mnat=(a-b).mean()*1000,saved_mnat=(a-c).mean()*1000,residual_mnat=(c-b).mean()*1000,fraction_pc=frac))
    return frac
def cite(pan,x):
    for name in ('D64','sinkK','Raw'):
        for row in subset(prior,panel=pan,model=model,baseline=titles[name]):
            assert abs(float(row['saving'])-1000*(x[name]-x['Mass']).mean())<1e-8
for tag,model in models.items():
    for panel in ('Exam','Math'):
        exam=panel=='Exam';name=panel.lower()
        x,src=getx(prev(tag,'held' if exam else 'math'),128 if exam else 96,96 if exam else 0)
        if not exam:
            if tag=='mis':
                y,a=getx(read(old/'mis_Math_loss.csv'),96,0)
                for key in ('sinkK','MSE','D64'):x[key]=y[key]
            else:
                rr=subset(pairs,panel='Math',model=model)
                a=[t['source'] for t in rr]
                for key in ('sinkK','MSE','D64'):x[key]=vec(rr,key)
            assert a==src
        y,a=getx(combine(tag,name),128 if exam else 96,96 if exam else 0)
        assert a==src
        y['BF']=y.pop('ref')
        mergeeq(x,y)
        cite('Exam new' if exam else 'Math',x)
        record(panel,x)
        f=frac(panel,x)
        T={k:effects(panel+' external',panel,k,x) for k in extcodes if k in x}
        short[model,panel]=(x,T,f)
        if set(extcodes)<=set(x):
            absrows.append([panel,model]+[stat(x[j]) for j in ['BF','sinkK','MSE','D64','Raw','Energy','Mass']])
            ext.append([panel,model]+[stat(x[j]) for j in ['Axis','KIVI','HQQ','Pivot4','Sparse','Mass']])
    if provision(tag,'tail'):
        trial=combine(tag,'tail')
        if tag in ['mis','q38','q25']:trial+=prev(tag,'tail')
        X={}
        for name in sorted({r['mode'] for r in trial}):
            rr=sorted(subset(trial,mode=name),key=lambda t:int(t['item']))
            ids=[(t['sha'],int(t['item'])) for t in rr]
            if X:assert ids==check
            check=ids
            assert len(set(ids))==len(ids)==12 and all(int(t['labels'])==2048 for t in rr)
            X['sinkK' if name=='First' else name]=vec(rr,'loss')
        cite('Long',X);record('Long',X)
        assert [int(j) for _,j in check]==list(range(6))+list(range(12,18))
        for kind,val in X.items():
            for source,sl in [('WikiText',slice(6)),('Worked',slice(6,12))]:
                y=(val-X['Mass'])[sl]*1000
                domain.append(dict(model=model,source=source,method=titles[kind],n=len(y),nll_mean=val[sl].mean(),nll_sd=val[sl].std(ddof=1),saving_mnat=y.mean(),sd=y.std(ddof=1),wins=int((y>0).sum()),losses=int((y<0).sum())))
        if provision(tag,'refit'):
            maps=data(tag,'calmaps')
            assert len(maps)==depth[tag]*(4 if tag=='q25' else 8)*4
            assert all(len(t['bits'])==129 and sum(map(int,t['bits'][1:]))==256 for i,t in enumerate(maps))
            units={'Mass':X['Mass']}
            original={(t['layer'],t['head']):t['bits'] for t in subset(maps,method='Mass')}
            assert all(sum(a!=b for a,b in zip(t['bits'],original[t['layer'],t['head']]))==int(t['changed']) for t in maps)
            tags={'Repeat':'New wiki','Mathcal':'Math calibration','Blend':'Half each'}
            titles.update(tags)
            for name,label in [('Mass','Original'),*list(tags.items())]:
                if name!='Mass':
                    rr=sorted(subset(data(tag,'refit'),mode=name),key=lambda t:int(t['item']))
                    assert [(t['sha'],int(t['item'])) for t in rr]==check
                    units[name]=vec(rr,'loss')
                    effects('Calibration','Long',name,units)
                change=vec(subset(maps,method=name),'changed').sum()/128/(len(maps)//4)*100
                delta=(X['sinkK']-units[name])*1000
                calibration.append([model,label,'%.1f'%change,stat(delta[:6],2),stat(delta[6:],2),stat(delta,2),stat(units[name],4)])
                transfer.append(dict(model=model,calibration=label,change=change,wiki=delta[:6].mean(),worked=delta[6:].mean(),all=delta.mean(),nll=units[name].mean()))
        f=frac('Long',X)
        methods=['sinkK','Raw','D64','KIVI','HQQ','Sparse','Axis']
        T={k:effects('Long','Long',k,X) for k in methods if k in X}
        longtab.append((model,X,T,f))
    for task in ('Choice','Color'):
        C=task=='Choice';code='letter' if C else 'recall'
        special=tag in ('ll','mini')
        if special and not provision(tag,code):continue
        combined=combine(tag,code)
        if C and tag=='ll' and provision(tag,'space'):
            aligned=data(tag,'space')
            assert len(aligned)==len(combined)==4200
            bare={(t['item'],t['method']):t for t in combined}
            assert len(bare)==4200
            details=[]
            for t in aligned:
                h=bare[t['item'],t['method']]
                assert all(h[k]==t[k] for k in ['source','answer','length'])
            for name in sorted(set(r['method'] for r in aligned)):
                rr=subset(aligned,method=name)
                details.append(dict(method=name,bare=sum(int(x['bare']==x['answer']) for x in rr),spaced=sum(int(x['match']) for x in rr),greedy_spaced=sum(int(x['exact']) for x in rr),prefer_space=sum(float(x['logmassdiff'])>0 for x in rr),median_logmass=np.median(vec(rr,'logmassdiff')),replay_diff=sum(x['bare']!=bare[x['item'],x['method']]['pick'] for x in rr)))
            write('letterforms39',details)
            combined=aligned
        if not special:
            combined+=read(old/(tag+('_accuracy.csv' if C else '_causal.csv')))
            combined+=prev(tag,'choice' if C else 'recall')
            if not C:combined+=prev(tag,'ranks')
        X={};counts={}
        for name in ['BF','sinkK','D64','MSE','Odds','Joint','Energy','Weighted','Raw','Mass','KIVI','HQQ','Axis','Sparse']+(['Pivot4'] if C else []):
            key=({'BF':'ref'} if C else {'sinkK':'First','Odds':'Keys'}).get(name,name)
            trial=subset(combined,**{('method' if C else 'mode'):key})
            if not trial:continue
            trial.sort(key=lambda t:int(t['item']) if C else (int(t['doc']),int(t['bin'])))
            ident=[tuple(t[j] for j in (['item','source','length','answer'] if C else ['doc','sha','bin','depth','answer'])) for t in trial]
            if X:assert src==ident,(tag,task,name,src[0],ident[0])
            src=ident
            assert len(ident)==len(set(ident))==(280 if C else 384)
            y=vec(trial,'match' if C else 'correct')
            if not C:assert len(set(vec(trial,'doc')))==24 and (np.diff(vec(trial,'doc').reshape(24,16),axis=1)==0).all()
            X[name]=y if C else y.reshape(24,16).mean(1)
            counts[name]=int(y.sum())
        record(task,X)
        T={k:effects(task,task,k,X,True) for k in X if k not in ('Mass','BF')}
        direct.append((task,model,counts,T))


    if tag in ('q25','mis') and all(provision(tag,'span'+str(u)+'x') for u in (8192,32768)):
        for L in [8192,32768]:
            trial=data(tag,'span'+str(L)+'x')
            X={}
            for name in ('BF','First','KIVI','D64','Raw','Mass'):
                rr=subset(trial,mode=name)
                ident=[(t['item'],t['endhash']) for t in rr]
                if X or L==32768:assert ident==orig
                orig=ident
                assert len(rr)==len(set(ident))==12 and all(int(x['labels'])==2048 and int(x['length'])==L for x in rr)
                X['sinkK' if name=='First' else name]=vec(rr,'loss')
            title='Matched '+str(L)
            record(title,X)
            T={k:effects('Matched',title,k,X) for k in ('sinkK','KIVI','D64','Raw')}
            spans.append((model,L,X,T))
            if L==8192:small=X
            else:
                # Variation in compression loss at fixed targets, reference subtracted.
                delta={k:(X[k]-X['BF'])-(small[k]-small['BF']) for k in X}
                record('Change in compression cost',delta)
                for k in ('sinkK','KIVI','D64','Raw'):effects('Interaction','32K minus 8K',k,delta)
model=models['mini']
for size,num in [(8192,1),(32768,2)]:
    for task,label in [('niah_multikey_3','UUID'),('vt','VT')]:
        files=[base/f'mini_{size}_{task}_{shard}of{num}.csv' for shard in range(num)]
        if not all(f.exists() for f in files):continue
        import json
        rr=sum([read(f) for f in files],[])
        X={}
        for method in ('BF','First','KIVI','D64','Raw','Mass'):
            trial=sorted(subset(rr,mode=method),key=lambda x:int(x['item']))
            assert [int(t['item']) for t in trial]==list(range(32))
            ids=[(t['sha'],t['answers'],t['length']) for t in trial]
            if X:assert ids==ref
            ref=ids
            for t in trial:
                refs=json.loads(t['answers']);s=json.loads(t['generated']).lower()
                assert len(refs)==(1 if label=='UUID' else 5)
                assert abs(sum(r.lower() in s for r in refs)/len(refs)-float(t['score']))<1e-8
                assert int(t['tokens'])<=(128 if label=='UUID' else 30)
            X['sinkK' if method=='First' else method]=vec(trial,'score')
        panel='RULER '+str(size)+' '+label
        record(panel,X)
        for k in ('sinkK','KIVI','D64','Raw'):effects('RULER '+label,panel,k,X,True)
        ruler.append([label,str(size//1024)+'K',str(int(vec(trial,'length').min()))+'--'+str(int(vec(trial,'length').max()))]+[stat(100*y,1) for y in X.values()])
adjust()
for x in prior:
    if x['panel'] in ('Long','Choice','Color'):continue
    row={k:float(v) if k in ('p','holm','saving','sd') else v for k,v in x.items() if k not in ('holm_all','all_count')}
    tests.append(row)
h=0
for j,t in enumerate(sorted(tests,key=lambda u:u['p'])):
    h=min(1.,max(h,(len(tests)-j)*t['p']))
    t.update(holm_all=h,all_count=len(tests))
def original(panel,m,name):
    return subset(tests,panel=panel,model=m,baseline=titles[name],family='Exam cache')[0]
def num(y):return '%.4f'%y.mean()
def val(y,t):
    return '$'+num(y)+(r'^{*}' if t['holm']<.05 else '')+'$'
for m in models.values():
    x,t,f=short[m,'Exam']
    if 'HQQ' in x:
        primary.append([m,num(x['BF']),num(x['sinkK']),num(x['KIVI']),num(x['HQQ']),num(x['D64']),num(x['Raw']),r'\textbf{'+num(x['Mass'])+'}',eff(original('Exam new',m,'sinkK')),r'$%.1f\%%$'%f])
    for panel in ('Exam','Math'):
        x,t,f=short[m,panel]
        if set(extcodes)<=set(t):exttests.append([panel,m]+[eff(t[k]) for k in extcodes])
tex('primarydata39',primary)
tex('absolute39',absrows)
tex('extdata39',ext)
tex('external39',exttests)
tex('long39',[[m]+[stat(X[k]) for k in ('BF','sinkK','KIVI','HQQ','D64','Raw','Mass')]+[r'$%.1f\%%$'%f] for m,X,T,f in longtab if 'HQQ' in X])
tex('longdiff39',[[m]+[eff(T[k]) for k in ['sinkK','KIVI','HQQ','D64','Raw','Sparse']] for m,X,T,f in longtab if 'HQQ' in X])
tex('span39',[[m,str(L//1024)+'K']+[stat(y) for y in X.values()]+[eff(T['D64'])] for m,L,X,T in spans])
tex('rulerdata39',ruler)
dr=[]
for task,m,X,T in sorted(direct,key=lambda e:e[0]):
    if 'HQQ' in X and 'KIVI' in X:
        dr.append([task,m]+[X[n] for n in ('BF','sinkK','KIVI','HQQ','D64','Sparse','Raw','Energy','Weighted','Mass')]+[eff(T[n]) for n in ('sinkK','D64')])
tex('direct39',dr)
write('tests39',tests)
write('scores39',scores)
write('recovery39',recovery)
print('total',len(tests))


mainlong=[]
for m,X,T,f in longtab:
    dt=[r for task,model1,r,_ in direct if task=='Color' and model1==m]
    if dt:
        Y=dt[0]
        mainlong.append([m]+[num(X[n]) for n in ['BF','sinkK','KIVI','D64','Raw','Mass']]+[Y[n] for n in ['BF','sinkK','D64','Raw','Mass']])
tex('longmainrows39',mainlong)
for spec in ['Exam','Math','Long','Color','Choice']:
    for key in ['KIVI','HQQ','D64','First K','MSE allocation']:
        rr=[x for x in tests if x['panel']==spec and x['baseline']==key]
        if rr:print(spec,key,len(rr),''.join('+' if x['holm_all']<.05 and x['saving']>0 else '-' if x['holm_all']<.05 else '*' if x['holm']<.05 else '.' for x in rr))


timing=[]
for run in ['decode','allcodec']:
    if not (base/f'mini_{run}4.csv').exists():continue
    new=run=='allcodec'
    ts=rows('mini','write39' if new else 'time39')
    rates=[]
    for b in (1,4):
        rr=rows('mini',run+str(b))
        assert len(rr)==(25 if new else 20)
        assert np.allclose(vec(rr,'throughput')*vec(rr,'elapsed'),b*64)
        assert vec(rr,'check').max()<.002
        rates.append(rr)
    timing=[]
    for k0,k1 in [('First','sinkK'),('KIVI','KIVI'),('Mass','Mass')]+([('HQQ','HQQ')] if new else []):
        a=subset(ts,mode=k0)
        assert len(a)==12 and set(vec(a,'bytes'))=={10240}
        vals=[vec(subset(r,method=k1),'throughput') for r in rates]
        timing.append([titles[k1],10240,int(a[0]['link']),f"{vec(a,'peak').max()/1048576:.3f}",stat(vec(a,'per_us'),2)]+[stat(y,2) for y in vals])
    tex('timing39' if new else 'timingpilot39',timing)
    rt=[]
    for b,rr in zip([1,4],rates):
        for k1 in ['ref','sinkK','KIVI','Mass']+(['HQQ'] if new else []):
            a=subset(rr,method=k1)
            assert sorted(vec(a,'repeat'))==list(range(5))
            vals=vec(a,'throughput')
            rt.append(dict(batch=b,method='BF16' if k1=='ref' else titles[k1],mean=vals.mean(),sd=vals.std(ddof=1),max_error=max(vec(a,'check'))))
    write('timing39' if new else 'timingpilot39',rt)
    print(run,max(x['max_error'] for x in rt))

tex('calibration39',calibration)
write('calibration39',transfer)
write('domain39',domain)

if provision('mini','copy'):
    detail=data('mini','copy')
    summary=[]
    for L in (8192,32768):
        for mode in ['BF','First','KIVI','D64','Raw','Mass']:
            obs=subset(detail,mode=mode,size=str(L))
            ref=[]
            for f in sorted(base.glob(f'mini_{L}_niah_multikey_3_*.csv')):ref+=subset(read(f),mode=mode)
            assert len(obs)==len(ref)==32
            assert all(t['sha']==u['sha'] and int(t['category']=='target')==float(u['score']) for t,u in zip(obs,ref))
            q=Counter(t['category'] for t in obs)
            summary.append(dict(length=L,method=titles['sinkK' if mode=='First' else mode],**{key:q[key] for key in ('target','distractor','key','novel','malformed')}))
    write('uuid39',summary)

assert len(tests)==364 and len(direct)==10 and len(spans)==4 and len(ruler)==4 and len(calibration)==8
assert len(list(base.glob('*.csv')))==94
assert all(0<=float(t['p'])<=float(t['holm'])<=float(t['holm_all'])+1e-12 for t in tests)
assert all(math.isfinite(float(t['saving'])) and abs(float(t['variance'])-float(t['sd'])**2)<1e-6 for t in tests)
assert all(abs((t['saved_mnat']+t['residual_mnat'])-t['baseline_gap_mnat'])<1e-7 for t in recovery)
assert all(int(t['n'])==int(t['wins'])+int(t['losses'])+int(t['ties']) for t in tests)
assert len({(t['model'],t['family'],t['panel'],t['baseline']) for t in tests})==len(tests)
assert all((dest/(k+'.tex')).exists() for k in ['span39','long39','direct39','primarydata39','longmainrows39','calibration39','rulerdata39','timing39'])
print('Full comparison, units, rate and coverage checks passed.')
