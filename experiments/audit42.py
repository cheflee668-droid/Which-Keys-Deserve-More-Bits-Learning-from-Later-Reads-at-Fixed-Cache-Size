"CPU verification and paired analyses for the frozen-layout experiment."
from pathlib import Path
import numpy as np,math,csv,sys
from collections import Counter
here=Path(__file__).resolve().parent
root=Path(sys.argv[1]) if len(sys.argv)>1 else here
base=here/'measure42'
old=root/'measure37'
dest=here/'generated42'
dest.mkdir(exist_ok=True)
def read(f):
    with f.open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))
def rows(t,k):return read(base/(t+'_'+k+'.csv'))
def subset(t,**d):return [x for x in t if all(x[k]==v for k,v in d.items())]
def vec(t,k):return np.array([float(x[k]) for x in t])
def tex(s,lines):
    if not lines:return
    assert len(set(map(len,lines)))==1 and all(str(w) for line in lines for w in line)
    (dest/(s+'.tex')).write_bytes(''.join((r'\addlinespace[2pt]'+'\n' if j and j%5==0 and s in ('main42','joint42','ctrl42','fixed42') else (r'\addlinespace[2pt]'+'\n' if (s=='swaps42' and j in [2,4,6]) or (s=='device42' and j==3) else ''))+' & '.join(map(str,line))+r'\\'+'\n' for j,line in enumerate(lines)).encode())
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
        elif n==280 or (n==64 and fam=='Greedy GSM') or (n==32 and fam=='RULER UUID new'):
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


from collections import defaultdict
import json
titles.update(BF='BF16',Flat='Flat',First='First K',Paired='Paired',ChanMix='ChanMix',MixKVQ='MixKVQ',AATC='AATC',CK='ChanMix keys',MK='MixKVQ keys repacked',AK='AATC keys',Full='Full sequence',MXVonly='Native K + MixKVQ V',MXKonly='MixKVQ K + native V',MXplusV='Original MixKVQ K + shared V',PairedKmxV='Paired K + MixKVQ V',MxMask='Explicit mask',MXV='V128',Rot128='H128',Rot64='H64',Id64='V64',Id32='V32',NoV='Zero V',Upper='V128 second half',Lower='V128 first half')
def test(fam,panel,model,metric,x,ref='Paired',controls=()):
    for name in controls:
        y=x[name];z=x[ref]
        factor=100. if metric=='accuracy' else 1000.
        diff=(z-y)*factor if metric=='accuracy' else (y-z)*factor
        assert len(y)==len(z) and np.isfinite(diff).all()
        tests.append(dict(family=fam,panel=panel,model=model,metric={'accuracy':'generation (percentage points)','loss':'NLL (mnat/token)','kl':'output KL (mnat/token)'}[metric],baseline=titles[name],method=titles[ref],n=len(y),baseline_mean=y.mean(),baseline_sd=y.std(ddof=1),method_mean=z.mean(),method_sd=z.std(ddof=1),saving=diff.mean(),sd=diff.std(ddof=1),variance=diff.var(ddof=1),wins=int((diff>0).sum()),losses=int((diff<0).sum()),ties=int((diff==0).sum()),_x=diff))
def summary(m,task,k,metric,x):
    scores.append(dict(model=m,panel=task,method=titles[k],metric=metric,n=len(x),mean=x.mean(),sd=x.std(ddof=1),variance=x.var(ddof=1)))
def batches(rr,n):
    by={k:subset(rr,method=k) for k in dict.fromkeys(a['method'] for a in rr)}
    ids=[a['sha'] for a in by['BF']]
    assert len(set(ids))==len(ids)==n
    for k,d in by.items():
        assert [a['sha'] for a in d]==ids,k
        assert [a['item'] for a in d]==[a['item'] for a in by['BF']]
    return by
shorts=['First','Raw','Flat','Weighted','CK','MK','AK']
official=['ChanMix','MixKVQ','AATC']
allc=['BF','Paired']+shorts+official
study={};audit=[];mechanism=[];outputs=[];partstats=[];labelrows=[];gen={};timing=[];mem=[]
for tag,model in models.items():
    for kind,T,n in [('common',512,64),('long',8064,10)]:
        if not (base/(tag+'_'+kind+'42.csv')).exists():continue
        r=rows(tag,kind+'42')
        by=batches(r,2*n)
        a=read(root/'measure41'/(tag+('_matched41.csv' if n==64 else '_long41.csv')))
        if T>512:a+=read(root/'measure41'/(tag+'_tuned41.csv'))
        cap=int(r[0]['cap']);nh=cap//(T*80)
        for j,alias in [('BF','BF'),('ChanMix','ChanMix16'),('MixKVQ','MixKVQ' if T==512 else 'MixKVQ2'),('Paired','Paired'),('AATC','AATC')]:
            rr={x['sha']:x for x in a if x['method']==alias}
            assert all(x['loss']==rr[x['sha']]['loss'] and x['prefixbytes']==rr[x['sha']]['prefixbytes'] for x in by[j]),(tag,j)
        assert (vec(by['BF'],'kl')==0).all()
        for j in allc:
            assert vec(by[j],'kl').min()>=-1e-7 and vec(by[j],'n').sum()==256*n
            sz=vec(by[j],'prefixbytes')
            if j=='MK':
                ch=8 if T>512 else 1
                assert (sz==cap//2+nh*(1024+T*(270+2*ch)//8+T//128*127*4)).all()
            if j!='BF':assert sz.max()<=cap and sz.min()>.995*cap
            if j in ('CK','AK','Raw','First','Paired','Flat','Weighted'):assert (sz==cap).all()
        for metric,unit in [('loss','NLL'),('kl','KL')]:
            a={j:vec(by[j],metric) for j in allc}
            study[tag,T,metric]=a
            for j,y in a.items():
                for sub,ix in [('Wiki',slice(0,n)),('GSM',slice(n,None)),('both',slice(None))]:
                    summary(model,str(T)+' '+sub,j,metric,y[ix])
            test('Matched '+unit+' '+str(T),str(T)+' both sources',model,metric,a,controls=shorts+(official if metric=='kl' else []))
            for q,k0 in zip(official,['CK','MK','AK']):
                terms=[(a[q]-a[k0]),(a[k0]-a['First']),(a['First']-a['Paired'])]
                assert np.max(abs(sum(terms)-(a[q]-a['Paired'])))<1e-12
                outputs.append(dict(model=model,T=T,codec=q,metric=metric,total=1000*sum(terms).mean(),value_and_rate=1000*terms[0].mean(),other_key_design=1000*terms[1].mean(),allocation=1000*terms[2].mean(),shared_V=1000*(a[k0]-a['Paired']).mean(),bytes_shared=int(by[k0][0]['prefixbytes']),cap=cap))
    if tag!='q25':continue
    for panel,kind,other in [('GSM','common','value'),('NewGSM','new','valnew'),('Wiki','common','value'),('NewWiki','new','valnew')]:
        data=subset(rows(tag,kind+'42'),panel=panel);d=batches(data,64)
        ref=vec(d['BF'],'loss')
        r={name:vec(x,'loss') for name,x in d.items()}
        test('Qwen value swaps',panel,model,'loss',r,ref='BF',controls=['MixKVQ','MXKonly','MXVonly','PairedKmxV'])
        sub=subset(rows(tag,kind+'groups42'),panel=panel)
        for name,x in d.items():
            j=subset(sub,method=name)
            for key in ['n','loss','kl']:
                y=vec(j,key).reshape(-1,3).sum(1)
                assert np.allclose(y if key=='n' else y/128,vec(x,key),atol=1.e-8),key
            partstats.append(dict(panel=panel,model=model,method=titles[name],wins=int((r[name]<ref).sum()),loss=r[name].mean(),diff=(r[name]-ref).mean()*1000,sd=(r[name]-ref).std(ddof=1)*1000,kl=vec(x,'kl').mean()*1000,top_agreement=vec(x,'top').mean()/128,**{k:1000*vec(subset(j,kind=k),'saving').sum()/8192 for k in ['digit','word','other']}))
        cols=['Full','MixKVQ','MxMask','MXKonly','MXVonly','MXplusV','PairedKmxV','Paired']
        audit.append([panel.replace('New','New ')]+['$%+.2f$'%(1000*(r[k]-ref).mean()) for k in cols])
        audit.append(['KL']+['%.2f'%(1000*vec(d[k],'kl').mean()) for k in cols])
        if (base/(tag+'_'+other+'42.csv')).exists():
            q=batches(subset(rows(tag,other+'42'),panel=('New'+panel if not panel.startswith('New') else panel)),64)
            assert all(vec(x,'mismatches').sum()==0 and vec(x,'checked').min()>0 for x in q.values())
            for key,j in [('BF','BF'),('Paired','Paired'),('MXV','PairedKmxV')]:
                assert [y['sha'] for y in q[key]]==[y['sha'] for y in d[j]]
                assert np.array_equal(vec(q[key],'loss'),r[j])
            for k,x in q.items():
                for metric in ('loss','kl'):
                    summary(model,'Value '+panel,k,metric,vec(x,metric))
            mechanism.append([panel.replace('New','New ')]+['$%+.2f$'%(1000*(vec(q[k],'loss')-ref).mean()) for k in ['Paired','Id32','Id64','Rot64','MXV','Rot128','Lower','Upper','NoV']])
tex('swaps42',audit);tex('vstudy42',mechanism)
write('bridge42',outputs);write('auditrows42',partstats)

seqs=['BF','First','Raw','Flat','Weighted','Mass']
num=[]
for tag in ('ll','mis'):
    model=models[tag]
    g=rows(tag,'gsm42')
    ext=rows(tag,'extend42') if tag=='ll' else []
    assert sum(r['ended']=='0' for r in g)==len(ext)
    for r in g:
        if r['ended']=='0':
            x,=subset(ext,method=r['method'],item=r['item'])
            assert x['original']==r['digest'] and int(x['limit'])==8192
            assert x['correct']=='0' and x['ended']=='0'
        assert int(r['correct'])==int(r['answer']==r['pred'])
    for fam,panel,data,size in [('Greedy GSM','GSM8K',g,64),('RULER UUID new','UUID',subset(rows(tag,'ruler42'),task='niah_multikey_3'),32),('RULER VT new','Variables',subset(rows(tag,'ruler42'),task='vt'),32)]:
        rr=batches(data,size)
        keys=[k for k in seqs if k in rr]
        assert len(keys)==(6 if size==64 else 5)
        if size==32:
            for r in data:
                assert int(r['prompt'])+int(r['cap'])<=8192 and int(r['tokens'])<=int(r['cap'])
                ans=json.loads(r['answers'])
                s=json.loads(r['generated']).lower()
                assert abs(np.mean([k.lower() in s for k in ans])-float(r['score']))<1.e-6
        x={k:vec(rr[k],'correct' if size==64 else 'score') for k in keys}
        test(fam,panel,model,'accuracy',x,ref='Mass',controls=keys[:-1])
        for k,y in x.items():
            summary(model,panel,k,'accuracy',y)
        gen[tag,panel]=x
        print(tag,panel,{k:round(y.sum(),3) for k,y in x.items()})
for tag in ('mini','ll','mis'):
    data=rows(tag,'peak42')
    fields=['Key','GEMM','Value','Mass','Tight','KIVI']
    vals=[]
    for k in fields:
        r=subset(data,mode=k)
        assert len(r)==3 and len(set(vec(r,'peak')))==1
        assert max(vec(r,'after'))==0 and max(vec(r,'mismatched_value_bytes'))==0
        if k in ['Mass','Tight','KIVI']:assert (vec(r,'bytes')==(10240 if tag=='mini' else 40960)).all()
        vals.append('%g'%(float(r[0]['peak'])/1024))
    mem.append([models[tag]]+vals+[r[0]['checked_value_bytes']])
tex('mem42',mem)
for tag in ('ll','mis'):
    if not (base/(tag+'_bench42.csv')).exists():continue
    data=rows(tag,'bench42')
    assert len(data)==55 and vec(data,'rel').max()<.04
    assert vec(data,'weights').min()+12*(2**30)>vec(data,'device').max()
    print(tag,'weights, GiB',int(data[0]['weights'])/2**30,'max err',max(vec(data,'rel')))
    for B in (1,4,12):
        a=[models[tag],B]
        for method in ['BF','First','Mass','KIVI']:
            r=subset(data,method=method,batch=str(B))
            if B==12 and method=='BF':
                a.append(r'\multicolumn{2}{c}{$%.2f$ GiB minimum}'%(int(data[0]['weights'])/2**30+12))
                a.append('join')
                continue
            assert len(r)==5 and all(int(x['payload'])==B*(2**30 if method=='BF' else 5*2**25) for x in r)
            assert np.allclose(64*B/vec(r,'sec'),vec(r,'rate'))
            a.extend([stat(vec(r,'rate'),1),'%.2f'%(max(vec(r,'peak'))/2**30)])
        timing.append(a)
tex('device42',timing)
ft=dest/'device42.tex'
if ft.exists():ft.write_bytes(ft.read_bytes().replace(b' & join',b''))
sites=[]
for kind,other in [('site','common'),('sitenew','new')]:
    if not (base/('q25_'+kind+'42.csv')).exists():continue
    d=batches(rows('q25',kind+'42'),64)
    sub=batches(subset(rows('q25',other+'42'),panel='GSM' if kind=='site' else 'NewGSM'),64)
    for k,o in [('BF','BF'),('Paired','Paired'),('MXV','PairedKmxV')]:
        assert [r['sha'] for r in d[k]]==[r['sha'] for r in sub[o]]
        assert (vec(d[k],'loss')==vec(sub[o],'loss')).all()
    for j in range(14,28):
        for direction,ctrl in [('add','Paired'),('drop','Upper')]:
            kk=direction+str(j)
            y=1000*(vec(d[kk],'loss')-vec(d[ctrl],'loss'))
            sites.append(dict(panel=kind,layer=j,action=direction,shift=y.mean(),sd=y.std(ddof=1),n=len(y),kl=1000*vec(d[kk],'kl').mean(),wins=int((y<0).sum())))
    print(kind, 'first layer by marginal saving (one-based)', min(subset(sites,panel=kind,action='add'),key=lambda r:r['shift'])['layer']+1)
write('sites42',sites)
adjust()
prior=read(root/'generated41'/'tests41.csv')
joined=prior+tests
h=0
for i,t in enumerate(sorted(joined,key=lambda a:float(a['p']))):
    h=min(1.,max(h,(len(joined)-i)*float(t['p'])))
    t.update(holm_all=h,all_count=len(joined))
print(len(tests),len(joined))
assert len(joined)==841
write('tests42',joined)
write('scores42',scores)
def rowtest(fam,m,k):
    t,=subset(tests,family=fam,model=m,baseline=titles[k]);return t
main=[];joint=[]
for T in (512,8064):
    for tag,model in models.items():
        loss=study[tag,T,'loss']
        main.append([T,model]+['%.4f'%loss[k].mean() for k in ['BF','Paired']]+[eff(rowtest('Matched NLL '+str(T),model,k),False) for k in shorts])
        kl=study[tag,T,'kl']
        joint.append([T,model]+['$%.2f%s$'%(1000*kl[k].mean(),r'^{*}' if k!='Paired' and rowtest('Matched KL '+str(T),model,k)['holm']<.05 else '') for k in ['Paired']+shorts+official])
tex('main42',main);tex('joint42',joint)
for tag in ('ll','mis'):
    model=models[tag]
    a=[model]
    for fam,panel in [('Greedy GSM','GSM8K'),('RULER UUID new','UUID'),('RULER VT new','Variables')]:
        for k,y in gen[tag,panel].items():
            val=f'{y.sum():.0f}' if panel!='Variables' else f'{100*y.mean():.1f}'
            a.append('$'+val+(r'^{*}' if k!='Mass' and rowtest(fam,model,k)['holm']<.05 else '')+'$')
    num.append(a)
tex('greedy42',num)

direction=[]
for fname,baseline,n in [('local','common',64),('localnew','new',64),('locallong','long',10)]:
    for source in ('Wiki','GSM'):
        # The helper labels the fresh diagnostic branch 'New' in every file.
        # The matching token hash and the file name identify the sample.
        by=batches(subset(rows('q25',fname+'42'),panel='New'+source),n)
        panel=('New' if baseline=='new' else '')+source
        orig=batches(subset(rows('q25',baseline+'42'),panel=panel),n)
        for k in ['BF','MixKVQ','Paired']:
            assert [r['sha'] for r in by[k]]==[r['sha'] for r in orig[k]]
            for key in ['loss','kl']:assert np.array_equal(vec(by[k],key),vec(orig[k],key))
        for k,data in by.items():
            assert vec(data,'mismatches').max()==0
            x=(vec(data,'loss')-vec(by['BF'],'loss'))*1000
            y=(vec(data,'entropy')-vec(by['BF'],'entropy'))*1000
            direction.append(dict(sample=baseline,source=source,n=n,method=k,mean=x.mean(),sd=x.std(ddof=1),kl=vec(data,'kl').mean()*1000,entropy_change=y.mean(),wins=int((x<0).sum())))
        if n==64 and source=='GSM':
            d=subset(rows('q25','site42' if baseline=='common' else 'sitenew42'),method='add26')
            assert vec(d,'loss').tolist()==vec(by['Swap26'],'loss').tolist()
write('direction42',direction)
hashes=[{r['sha'] for r in subset(rows('q25',sample+'42'),method='BF')} for sample in ['common','new','long']]
assert len(set.union(*hashes))==276
assert len(sites)==56 and len(timing)==6 and len(mem)==3
assert len(list(base.glob('*.csv')))==30
for f in ('device42','main42','joint42','greedy42','swaps42','vstudy42','mem42'):
    assert (dest/(f+'.tex')).exists()
