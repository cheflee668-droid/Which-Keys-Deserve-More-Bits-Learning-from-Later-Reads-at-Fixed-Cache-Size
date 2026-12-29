"CPU verification and paired analyses for the frozen-layout experiment."
from pathlib import Path
import numpy as np,math,csv,sys
from collections import Counter
here=Path(__file__).resolve().parent
root=Path(sys.argv[1]) if len(sys.argv)>1 else here
base=here/'measure41'
old=root/'measure37'
dest=here/'generated41'
dest.mkdir(exist_ok=True)
def read(f):
    with f.open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))
def rows(t,k):return read(base/(t+'_'+k+'.csv'))
def subset(t,**d):return [x for x in t if all(x[k]==v for k,v in d.items())]
def vec(t,k):return np.array([float(x[k]) for x in t])
def tex(s,lines):
    if not lines:return
    assert len(set(map(len,lines)))==1 and all(str(w) for line in lines for w in line)
    (dest/(s+'.tex')).write_bytes(''.join((r'\addlinespace[2pt]'+'\n' if j and j%5==0 and s in ('effects41','comparison41','inter41') else '')+' & '.join(map(str,line))+r'\\'+'\n' for j,line in enumerate(lines)).encode())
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
        if n==20:
            c=np.zeros(len(rr),dtype=np.int64)
            for start in range(0,1<<20,4096):
                s=2*((np.arange(start,start+4096)[:,None]>>np.arange(20))&1)-1
                c+=(np.abs(s@X)>=np.abs(X.sum(0))-1e-10).sum(0)
            for t,p in zip(rr,c/1048576):t['p']=p
        elif n==12:
            s=2*((np.arange(4096)[:,None]>>np.arange(12))&1)-1
            for t,p in zip(rr,(np.abs(s@X)>=np.abs(X.sum(0))-1e-10).mean(0)):t['p']=p
        elif n==10:
            s=2*((np.arange(1024)[:,None]>>np.arange(10))&1)-1
            for t,p in zip(rr,(np.abs(s@X)>=np.abs(X.sum(0))-1e-10).mean(0)):t['p']=p
        elif n==280:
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

import forecast41,json
titles.update(Paired='Paired',Flat='Flat',Top='Top quarter',Rest='Complement',One41='One layer',Without41='All but one',ChanMix16='ChanMix',ChanMix8='ChanMix FP8',MixKVQ='MixKVQ',MixKVQ2='MixKVQ (long budget)',AATC='AATC')
pred=[];sites=[];layerdata=[];allmods={};full=[];trade=[];sizes=[]
analysis=['Wiki','Exam','Math','Stories']
def pair(v):return '$%+.2f$'%v if abs(v)>=.005 else '$0.00$'
def rnk(x):return x.argsort().argsort()
for tag,model in models.items():
    L=depth[tag]; forecast=forecast41.predict(tag,root)
    top=int(forecast['rank'].argmin())
    ratio=forecast['gap'].sum()/forecast['base'].sum()
    source=rows(tag,'sites41')
    record0=[]
    for panel in analysis:
        b=subset(source,panel=panel)
        assert [(int(x['layer']),int(x['item'])) for x in b]==[(i,j) for i in range(L) for j in range(24)]
        values={k:vec(b,k).reshape(L,24)*1e3 for k in b[0] if k not in ['panel','layer','item']}
        y=values['flat']-values['paired']
        for keys in [('first','early','later','live'),('uniform','alignment','centering','higher')]:
            assert np.max(abs(y-sum(values[k] for k in keys)))<1e-8
        target=y.mean(1)
        corr=np.corrcoef(rnk(forecast['gap']),rnk(target))[0,1]
        for i in range(L):
            layerdata.append(dict(model=model,panel=panel,layer=i,**{k:float(val[i]) for k,val in forecast.items()},joint=target[i],joint_sd=y[i].std(ddof=1),**{k:w[i].mean() for k,w in values.items()}))
        data=dict(model=model,panel=panel,relative=ratio,pred=top,best=int(target.argmax()),corr=corr,joint=y.mean(),sd=y.mean(0).std(ddof=1),at_top=target[top]/L,**{k:w.mean() for k,w in values.items()})
        sites.append(data)
        record0.append(data)
    a=record0[0]
    pred.append([model,'%.2f'%(ratio*100),str(top),' / '.join(str(c['best']) for c in record0),'%.2f'%a['corr']]+[pair(a[k]) for k in ['uniform','alignment','centering','higher','joint']])
    raw=rows(tag,'focus41')
    one=rows(tag,'one41');assert len(one)==640
    for name,n,k1,k2,start in [('Exam',128,'held38','exam40',0),('Math',96,'math38','math40',128),('Stories',96,None,None,224)]:
        if not one and k1:continue
        ds={}
        if k1:
            ds['Mass']=subset(read(root/'measure38'/(tag+'_'+k1+'.csv')),method='Mass')
            ds['Flat']=subset(read(root/'measure40'/(tag+'_'+k2+'.csv')),method='Flat')
        else:
            for key in ['Mass','Flat','Top','Rest']:ds[key]=subset(raw,method=key)
        if one:
            for key in ['One41','Without41']:ds[key]=sorted(subset(one,method=key),key=lambda x:int(x['item']))[start:start+n]
        ident=[x['source'] for x in ds['Mass']]
        assert len(set(ident))==n and len(ident)==n
        for key,r in ds.items():
            assert [x['source'] for x in r]==ident and all(x['labels']=='447' for x in r),(key,tag)
        u={k:vec(r,'loss') for k,r in ds.items()}
        assert all(np.isfinite(y).all() for y in u.values())
        record(name+' layer swap',u)
        r={}
        for key in ['Mass','One41','Without41','Top','Rest']:
            if key not in ds:continue
            if name!='Stories' and key=='Mass':
                r[key]=dict(saving=1000*(u['Flat']-u['Mass']).mean(),sd=1000*(u['Flat']-u['Mass']).std(ddof=1))
                continue
            family='Layer swap '+name if key in ['One41','Without41'] else 'Stories full and quarters'
            r[key]=effects(family,name,'Flat',u,key)
        allmods[model,name]=r
tex('pred41',pred)
write('positions41',sites)
write('layers41',layerdata)

prior=read(root/'generated40'/'tests40.csv')
for tag,model in models.items():
    L=depth[tag];m=rows(tag,'maps41');H=int(m[0]['heads'])
    assert len(m)==L
    amt=0
    for i,item in enumerate(m):
        assert int(item['layer'])==i
        w=json.loads(item['chanbits']);perm=json.loads(item['chanperm'])
        assert set(w)<={1,2,3} and sum(w)==256*H and sorted(perm)==list(range(128*H))
        for key in ('akey','aval'):
            w=json.loads(item[key])
            assert len(w)==128*H and min(w)>=0 and max(w)<=16
            amt+=sum(w)+16*int(item['groups'])
    assert amt==L*H*640
    for file,T,n in [('matched41',512,64),('long41',8064,10)]:
        assert (base/(tag+'_'+file+'.csv')).exists()
        data=rows(tag,file)
        use='MixKVQ' if n==64 else 'MixKVQ2'
        if n==10:
            if not (base/(tag+'_tuned41.csv')).exists():continue
            other=rows(tag,'tuned41')
            assert subset(other,method='BF')==subset(data,method='BF')
            data+=subset(other,method=use)
        main=['ChanMix16',use,'AATC']
        alt=(['MixKVQ'] if n==10 else (['ChanMix8'] if data[0]['f8status']=='finite' else []))
        cap=L*H*T*80
        mx=(1024+T*39920//512)*L*H
        size=dict(ChanMix16=cap,ChanMix8=cap,Paired=cap,BF=cap*32//5,MixKVQ=mx,AATC=amt*T//8,MixKVQ2=mx+15876*H*(L-math.ceil(520*L/15876)))
        assert all(int(row['cap'])==cap and size[row['method']]==int(row['prefixbytes']) and row['n']=='128' for row in data)
        assert size[use]<=cap and size[use]/cap>.999
        for key in ['BF','Paired']+main+alt:
            sizes.append(dict(model=model,T=T,method=titles[key],bytes_total=size[key],cap=cap,bits=size[key]*8/(L*H*T*128),slack=cap-size[key],f8=data[0]['f8status']))
        for name in ['Wiki','GSM']:
            trial=subset(data,panel=name)
            panel=str(T)+' '+name
            ids=[(x['item'],x['sha']) for x in subset(trial,method='BF')]
            assert len(set(ids))==n==len(ids)
            X={}
            for key in ['BF','Paired']+main+alt:
                a=subset(trial,method=key)
                assert [(x['item'],x['sha']) for x in a]==ids
                X[key]=vec(a,'loss')
                assert np.isfinite(X[key]).all()
            assert sum(map(len,X.values()))==len(trial)
            record(panel,X)
            effects0=[effects('Codec '+str(T),panel,k,X,'Paired') for k in main]
            full.append((str(T),model,name,X,main,effects0))
bylength={}
for T in ['512','8064']:
    for model in models.values():
        rr=[x for x in full if x[:2]==(T,model)]
        if len(rr)!=2:continue
        pool={k:np.concatenate([t[3][k] for t in rr]) for k in ['BF','Paired']+rr[0][4]}
        record(T+' both sources',pool)
        bylength[T,model]=[effects('Pooled codecs '+T,T+' both sources',key,pool,'Paired') for key in rr[0][4]]
adjust()
joined=prior+tests
h=0
for j,t in enumerate(sorted(joined,key=lambda r:float(r['p']))):
    h=min(1.,max(h,float(t['p'])*(len(joined)-j)))
    t.update(holm_all=h,all_count=len(joined))
    assert h+1.e-10>=float(t['holm'])
for model in models.values():
    for name in ['Exam','Math']:
        if (model,name) not in allmods:continue
        r=allmods[model,name]
        ans=next(t for t in prior if t['panel']==name and t['baseline']=='Flat' and t['method']=='Paired' and t['model']==model)
        assert abs(float(ans['saving'])-r['Mass']['saving'])<1.e-8
        r['Mass']={k:float(ans[k]) for k in ['saving','sd','holm']}
for name in ['Exam','Math','Stories']:
    for model in models.values():
        if (model,name) not in allmods:continue
        r=allmods[model,name]
        if 'One41' not in r:continue
        first=next(t for t in sites if t['model']==model and t['panel']==name)
        trade.append([name,model,pair(first['joint']),pair(first['at_top'])]+[eff(r[k]) for k in ['Mass','One41','Without41']])
tex('inter41',trade)
quarter=[]
for model in models.values():
    r=allmods[model,'Stories']
    quarter.append([model]+[eff(r[k]) for k in ('Top','Rest')])
tex('quarter41',quarter)
absrows=[];delta=[];mains=[]
for T in ['512','8064']:
    for name in ['Wiki','GSM']:
        for t,m,n,X,main,tests0 in full:
            if t!=T or n!=name:continue
            label=('Short' if T=='512' else 'Long')+' '+name
            absrows.append([label,m]+[stat(X[k]) for k in ['BF','Paired']+main])
            delta.append([label,m]+[eff(v) for v in tests0])
    for m in models.values():
        rr=[x for x in full if x[:2]==(T,m)]
        if len(rr)!=2:continue
        y=[np.concatenate([t[3][t[4][j]]-t[3]['Paired'] for t in rr])*1000 for j in range(3)]
        mains.append([('512' if T=='512' else '8K'),m]+[pair(x.mean()) for x in y])
compact=[]
for m in models.values():
    line=[m]
    for T in ['512','8064']:
        rr=[x for x in full if x[:2]==(T,m)]
        if len(rr)!=2:break
        line += ['%.4f'%np.mean([t[3][k] for t in rr]) for k in ['BF','Paired']]
        line += [eff(t,False) for t in bylength[T,m]]
    if len(line)==11:compact.append(line)
tex('compact41',compact)
tex('comparison41',absrows);tex('effects41',delta);tex('mainrows41',mains)
write('scores41',scores);write('budget41',sizes);write('tests41',joined)
for n in (512,8064):
    for k in ('ChanMix','MixKVQ' if n==512 else 'MixKVQ (long budget)','AATC'):
        a=subset(tests,family='Codec '+str(n),baseline=k)
        if a:print(n,k,'wins/sig/loss/all',sum(t['saving']>0 for t in a),sum(t['saving']>0 and t['holm']<.05 for t in a),sum(t['saving']<0 and t['holm']<.05 for t in a),len(a))
assert len(joined)==629 and len(compact)==5 and len(full)==20
print('Total comparisons',len(joined))
