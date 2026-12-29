"""Offline audit of the quantization interventions. Python and NumPy only."""
from pathlib import Path
from collections import defaultdict,Counter
import sys,csv,itertools,math,hashlib
import numpy as np
base=Path(__file__).resolve().parent
src=base/'measure50'
out=base/'generated50'
out.mkdir(exist_ok=True)
names={'mini':'Qwen2.5-1.5B','q25':'Qwen2.5-7B','q38':'Qwen3-8B','mis':'Mistral-7B','ll':'Llama 3-8B'}
depths=dict(mini=28,q25=28,ll=32,q38=36,mis=32)
def read(f):
    with f.open(encoding='utf-8-sig',newline='') as a:return list(csv.DictReader(a))
def write(name,rows):
    if not rows:return
    with (out/f'{name}.csv').open('w',encoding='utf8',newline='') as a:
        w=csv.DictWriter(a,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def tex(name,rows):
    if rows:(out/f'{name}.tex').write_bytes((''.join(' & '.join(str(x) for x in row)+r'\\'+'\n' for row in rows)).encode())
def vec(rows,key):
    return np.array([float(x[key]) for x in rows],float)
def summarize(a):
    return dict(n=len(a),mean=float(a.mean()),sd=float(a.std(ddof=1)),wins=int((a>0).sum()),losses=int((a<0).sum()))
def signed(r,sd=False,d=2):
    n='%%+.%df'%d
    return '$'+(n%r['mean'])+(r'\pm'+(n[0]+n[2:])%r['sd'] if sd else '')+('^{*}' if r['holm']<.05 else '')+'$'
def mark(t):return '^{*}' if t['holm']<.05 else ''
def mcnemar(w,l):
    n=w+l
    return min(1.,2*sum(math.comb(n,j) for j in range(min(w,l)+1))/(1<<n))
def signflip(items):
    # Paired randomization on the prompt, including both domains in each test.
    if not items:return
    n=len(items[0][1])
    if n<=20:
        for row,v in items:
            u=np.zeros(1)
            for x in v:u=np.concatenate((u+x,u-x))
            row['p']=float(np.mean(np.abs(u)>=abs(v.sum())-1.e-10))
    else:
        m=np.stack([v for r,v in items],axis=1)
        hits=np.zeros(len(items),int)
        rng=np.random.default_rng(502026)
        target=np.abs(m.sum(0))-1.e-10
        for i in range(100):
            z=rng.integers(0,2,size=(1000,n),dtype=np.int8)*2-1
            hits+=(np.abs(z.astype(float)@m)>=target).sum(0)
        for (row,_),h in zip(items,hits):row['p']=float((h+1)/100001)
def holm(rows):
    largest=0
    for j,t in enumerate(sorted(rows,key=lambda s:s['p'])):
        largest=max(largest,min(1.,t['p']*(len(rows)-j)))
        t.update(holm=largest,family_size=len(rows))
samples={}
effects={}
raws=[]
domain=[]
scores={}
headers={}
def test(family,tag,method,reference,v,metric='loss'):
    assert np.isfinite(v).all()
    info=dict(family=family,model=tag,method=method,reference=reference,metric=metric,**summarize(v))
    effects.setdefault(family,[]).append((info,v))
    samples[family,tag,method,reference]=info
    return info
def process():
    for group,items in effects.items():
        if group in ('Math','UUID','Choice'):
            for row,diff in items:row['p']=mcnemar(row['wins'],row['losses'])
        else:signflip(items)
        holm([row for row,_ in items])
    write('paired50',[r for pairs in effects.values() for r,_ in pairs])
    write('absolute50',raws);write('domains50',domain)
def file(tag,name):return src/f'{tag}_{name}.csv'
def load(tag,name,n):
    xs=read(file(tag,name))
    groups=defaultdict(list)
    for x in xs:groups[x['method']].append(x)
    ids=None;arrays={}
    for method,rows in groups.items():
        rows.sort(key=lambda x:int(x['item']))
        assert len(rows)==n and len({x['item'] for x in rows})==n
        keys=[(r['item'],r['sha']) for r in rows]
        if ids is None:ids=keys
        assert ids==keys
        for metric in ('loss','kl','hits'):
            a=vec(rows,metric)
            assert np.isfinite(a).all()
            arrays[method,metric]=a
            raws.append(dict(setting=name,model=tag,method=method,metric=metric,mean=float(a.mean()),sd=float(a.std(ddof=1)),n=n,bytes=rows[0].get('bytes','rolling')))
            if name!='exam50':
                assert [r['panel'] for r in rows]==['Wiki']*(n//2)+['GSM']*(n//2)
                for panel,t in zip(('Wiki','GSM'),np.split(a,2)):
                    domain.append(dict(setting=name,model=tag,method=method,metric=metric,panel=panel,n=len(t),mean=t.mean(),sd=t.std(ddof=1)))
    assert np.max(abs(arrays['BF','kl']))==0
    return ids,arrays
core=['Fixed','Means','MSE','Flat','Paired']
ins=['Gain4','Clip4','Gain0','Clip0','Repair4','Shift4']
pool=['Head','Layer','Pool','Uniform3','Pool3','Uniform4','Pool4']
external=['KIVI','HQQ','D64','ChanMix','MixKVQ','AATC','AK','CK','PMV','MKV']
layerdata=[]
def main_scores(tag):
    depth=depths[tag]
    for name,n,aux in [('grid512_50',128,'codec512_50'),('long8064_50',40,'codec8064_50'),('exam50',128,None)]:
        if not file(tag,name).exists():continue
        ids,vals=load(tag,name,n)
        short=name=='grid512_50';exam=name=='exam50'
        code='Exam' if exam else ('Short' if short else 'Long')
        if aux and file(tag,aux).exists():
            keys,others=load(tag,aux,n)
            assert keys==ids
            for k,a in others.items():
                if k in vals:assert np.array_equal(a,vals[k]),(name,tag,k,np.max(abs(a-vals[k])))
                vals[k]=a
            for key in external:
                test(code+'Codecs',tag,key,'Paired',1000*(vals[key,'loss']-vals['Paired','loss']))
            for v,w in [('MixKVQ','PMV'),('MKV','Paired'),('MixKVQ','MKV'),('PMV','Paired'),('AATC','AK'),('ChanMix','CK')]:
                test(code+'Swap',tag,v,w,1000*(vals[v,'loss']-vals[w,'loss']))
        scores[tag,code]=vals
        for key in ('Fixed','MSE','Flat') if exam else core[:-1]:
            test(code+'Maps',tag,key,'Paired',1000*(vals[key,'loss']-vals['Paired','loss']))
        for metric in ('loss','kl'):
            for r,s in ([('Clip4','Gain4'),('Clip0','Gain0'),('Shift4','Repair4'),('Clip4','Repair4')] if short else [('Clip4','Gain4')]):
                test(code+'Grid'+metric,tag,r,s,1000*(vals[r,metric]-vals[s,metric]),metric)
        if exam:continue
        for k,l in ([('Pool','Head'),('Layer','Head'),('Pool','Fixed'),('Pool3','Uniform3'),('Pool4','Uniform4')] if short else [('Pool','Head'),('Pool','Fixed')]):
            test(code+'Rates',tag,k,l,1000*(vals[k,'loss']-vals[l,'loss']))
        if not short:continue
        rows=read(file(tag,'layers50'))
        assert len(rows)==depth*n*11
        for k in ('attn','mse','key','both','tv'):
            x=vec(rows,k).reshape(depth,11,n)
            keys=ins+['Paired','MSE','Flat','Fixed','Means']
            assert [row['method'] for row in rows[::n]]==keys*depth
            for i in range(depth):
                for j,method in enumerate(keys):
                    layerdata.append(dict(model=tag,layer=i+1,metric=k,method=method,mean=x[i,j].mean(),sd=x[i,j].std(ddof=1)))
            for j,method in enumerate(keys):vals[method,k]=x[:,j].mean(0)
            for r,s in [('Clip4','Gain4'),('Clip0','Gain0'),('Shift4','Repair4'),('Clip4','Repair4')]:
                test('Native'+k,tag,r,s,(1000 if k in ('attn','tv') else 1)*(vals[r,k]-vals[s,k]),k)
        print(tag,'4-exact clip vs full',[(k,round(float(np.mean(vals['Clip4',k]-vals['Gain4',k]))*1000,3)) for k in ('attn','key','both','kl','loss')])
def legacy():
    old=read(src/'prefix37.csv')
    stats=[]
    for tag,name in names.items():
        a=[x for x in old if x['model']==name and x['preserved']=='4']
        assert len(a)==12
        x=vec(a,'Plus_kl')-vec(a,'Gain_kl')
        y=(vec(a,'Plus')-vec(a,'Gain'))*1000
        b=read(file(tag,'jointpanel'))
        z=(vec(b,'Plus4_KL')-vec(b,'Gain4_KL')).reshape(-1,24)
        assert np.allclose(x,z.mean(0).reshape(-1,2).mean(1))
        stats.append(dict(model=tag,n=12,attn=x.mean(),nll=y.mean(),opposite=((x<0)&(y>0)).sum(),
                          layers=len(z),wiki_lower_layers=(z[:,:12].mean(1)<0).sum(),gsm_lower_layers=(z[:,12:].mean(1)<0).sum()))
    write('previous50',stats)
    if not file('q25','audit50').exists():return
    obs=read(file('q25','audit50'));layers=read(file('q25','auditlayers50'))
    detail=[]
    for method in ('Gain','Clip','GainV','ClipV','BF'):
        g=[a for a in obs if a['method']==method]
        assert len(g)==24
        for metric in ('loss','kl','sampled'):
            arr=vec(g,metric).reshape(12,2).mean(1)
            scores['legacy',method,metric]=arr
            detail.append(dict(method=method,metric=metric,mean=arr.mean(),sd=arr.std(ddof=1)))
            if metric=='loss' and method in ('Gain','Clip'):
                y=vec([u for u in old if u['model']=='Qwen2.5-7B' and u['preserved']=='4'],'Plus' if method=='Clip' else 'Gain')
                print('historical NLL abs max',method,abs(y-arr).max())
                assert np.max(abs(y-arr))<1.e-5
    for method in ('Gain','Clip'):
        a=[x for x in layers if x['method']==method]
        for metric in ('kl','value','sampled'):
            x=vec(a,metric).reshape(28,24).mean(0).reshape(12,2).mean(1)
            scores['legacy',method,'native_'+metric]=x
            detail.append(dict(method=method,metric='native_'+metric,mean=x.mean(),sd=x.std(ddof=1)))
    write('old_stages50',detail)
    for suffix in ('','V'):
        for metric in (('loss','kl','sampled','native_kl','native_sampled','native_value') if suffix=='' else ('loss','kl')):
            a=scores['legacy','Clip'+suffix,metric]-scores['legacy','Gain'+suffix,metric]
            test('Legacy','q25',metric+suffix,'full',a*(1 if metric=='native_value' else 1000),metric)
def generation():
    for f,fam,k,n,hit in [('gsm50','Math','method',256,'correct'),('uuid8192_50','UUID','mode',128,'score')]:
        if not file('mini',f).exists():continue
        rec=read(file('mini',f));ids=None
        for name in ['BF','Fixed','Paired','Flat','MSE']:
            v=sorted([x for x in rec if x[k]==name],key=lambda a:int(a['item']))
            u=[(x['item'],x['sha']) for x in v]
            if ids is None:ids=u
            assert ids==u and len(v)==n and len(set(j for j,s in u))==n
            a=vec(v,hit)
            assert set(a)<={0,1}
            scores[fam,name]=a
        for name in ['BF','Fixed','Flat','MSE']:
            test(fam,'mini','Paired',name,100*(scores[fam,'Paired']-scores[fam,name]),'accuracy')
def extra_tests():
    for tag in names:
        if (tag,'Short') not in scores:continue
        v=scores[tag,'Short']
        def diff(a,b,k='loss'):return v[a,k]-v[b,k]
        effect=1000*(diff('Clip4','Gain4')-diff('Clip0','Gain0'))
        test('PrefixInteraction',tag,'Four','Zero',effect,'change')
        for key in ('attn','kl','loss'):
            test('Centroid'+key,tag,'Means','Fixed',1000*diff('Means','Fixed',key),key)
        if ('MixKVQ','loss') in v:
            y=1000*(diff('MixKVQ','PMV')-diff('MKV','Paired'))
            test('InteractionKV',tag,'MixK','PairedK',y,'interaction')
        if (tag,'Exam') in scores:
            z=scores[tag,'Exam']
            test('RollingClip',tag,'Clip4','Gain4',1000*(z['Clip4','loss']-z['Gain4','loss']))

        for code in ['Short','Long','Exam']:
            if (tag,code) not in scores:continue
            h=scores[tag,code]
            for alt in (core[:-1] if code!='Exam' else ['Fixed','MSE','Flat']):
                dx=1000*(h[alt,'kl']-h['Paired','kl'])
                dy=1000*(h[alt,'loss']-h['Paired','loss'])
                test(code+'Fidelity',tag,alt,'Paired',dx,'kl')
                test(code+'Alignment',tag,alt,'Paired',dy-dx,'residual')
            for name in external:
                if (name,'kl') in h:
                    test(code+'ExternalKL',tag,name,'Paired',1000*(h[name,'kl']-h['Paired','kl']),'kl')
        for nm in core[:-1]:
            test('BlockedFidelity',tag,nm,'Paired',1000*diff(nm,'Paired','kl').reshape(-1,4).mean(1),'kl')
        for k in ['loss','kl','attn','both']:
            test('BlockedClip'+k,tag,'Clip4','Gain4',1000*diff('Clip4','Gain4',k).reshape(-1,4).mean(1),k)
        for code,T,n in [('Short',512,128),('Long',8064,40)]:
            f=f'fresh{T}_50'
            if not file(tag,f).exists():continue
            _,fitted=load(tag,f,n)
            v0=scores[tag,code]
            for mn in ['BF','Paired']:
                for metric in ['loss','kl']:
                    assert np.array_equal(fitted[mn,metric],v0[mn,metric])
            for mn in ['AATC','ChanMix','AK','CK']:
                for metric in ['loss','kl']:
                    test(code+'Refit'+metric,tag,mn,'Paired',1000*(fitted[mn,metric]-v0['Paired',metric]),metric)
                    test(code+'Shift'+metric,tag,mn,'Plain',1000*(fitted[mn,metric]-v0[mn,metric]),metric)
            scores[tag,code+'Refit']=fitted
        if file(tag,'intervene50').exists():
            data=read(file(tag,'intervene50'))
            assert len(data)==11*128
            orig={x['sha'] for x in read(file(tag,'grid512_50'))}
            assert len(orig)==128 and orig.isdisjoint(x['sha'] for x in data)
            fam=defaultdict(list)
            for x in data:fam[x['value'],x['method']].append(x)
            z={}
            for (value,method),rows in fam.items():
                assert [int(x['item']) for x in rows]==list(range(128))
                assert len({r['selection'] for r in rows})==1
                z[value,method,'n']=rows[0]['selection'].count('1')
                for key in ['kl','loss']:
                    arr=vec(rows,key)
                    z[value,method,key]=arr
                    raws.append(dict(setting='intervene'+value,model=tag,method=method,metric=key,mean=float(arr.mean()),sd=float(arr.std(ddof=1)),n=128,bytes='+2048'))
            scores[tag,'Transfer']=z
            for key in ['loss','kl']:
                for cond in ['Packed','Native']:
                    for name in ['Clip','Early','Late']:
                        test('Transfer'+cond+key,tag,name,'Gain',1000*(z[cond,name,key]-z[cond,'Gain',key]),key)
                for a,b in [('Key','KL'),('Both','KL'),('Key','Gain')]:
                    test('Policy'+key,tag,a,b,1000*(z['Packed',a,key]-z['Packed',b,key]),key)
                y=[z[cond,'Clip',key]-z[cond,'Gain',key] for cond in ['Packed','Native']]
                test('InteractionV'+key,tag,'Packed','Native',1000*(y[0]-y[1]),key)

def display():
    def absolute(v):return f'{v.mean():.4f}'
    def measure(v):return r'$%.4f\pm%.4f$'%(v.mean(),v.std(ddof=1))
    def t(group,tag,a,b):return samples[group,tag,a,b]
    tables=defaultdict(list)
    for tag,label in names.items():
        if (tag,'Short') not in scores:continue
        values=scores[tag,'Short']
        for k in (0,4):
            a,b='Clip'+str(k),'Gain'+str(k)
            rate=100*(values[a,'mse'].mean()/values[b,'mse'].mean()-1)
            tables['clipdata'].append([label,k,f'{rate:+.1f}',signed(t('Nativeattn',tag,a,b),True),
                         signed(t('ShortGridkl',tag,a,b),True),signed(t('ShortGridloss',tag,a,b),True)])
        tables['repairdata'].append([label]+[signed(t('ShortGridloss',tag,a,'Repair4'),True) for a in ('Clip4','Shift4')])
        tables['readoutdata'].append([label]+['$%+.2f$'%(1000*t('Native'+key,tag,'Clip4','Gain4')['mean']) for key in ('key','both')]+[
            signed(t('ShortGridkl',tag,'Clip4','Gain4')), '$%+.2f$'%(t('ShortGridloss',tag,'Clip4','Gain4')['mean']-t('ShortGridkl',tag,'Clip4','Gain4')['mean']),signed(t('ShortGridloss',tag,'Clip4','Gain4'))])
        tables['shortdata'].append([label,absolute(values['BF','loss'])]+[absolute(values[a,'loss']) for a in core])
        tables['pooldata'].append([label]+[signed(t('ShortRates',tag,a,b)) for a,b in [('Layer','Head'),('Pool','Head'),('Pool','Fixed'),('Pool3','Uniform3'),('Pool4','Uniform4')]])
        for code,prompt in [('Short','512'),('Long','8,064'),('Exam','Exam')]:
            if (tag,code) not in scores:continue
            v=scores[tag,code]
            subset=['Fixed','MSE','Flat'] if code=='Exam' else core[:-1]
            tables['fid'+code].append([label]+['%.2f'%(v['Paired','kl'].mean()*1000)]+[signed(t(code+'Fidelity',tag,a,'Paired'),True) for a in subset])
            tables['fidsmall'+code].append([label]+['%.2f'%(v['Paired','kl'].mean()*1000)]+[signed(t(code+'Fidelity',tag,a,'Paired')) for a in subset])
            tables['same'+code].append([label]+[signed(t(code+metric,tag,a,'Paired')) for a in ['MSE','Flat'] for metric in ['Fidelity','Alignment','Maps']])
            if code=='Exam':
                tables['examdata'].append([label,absolute(v['BF','loss']),measure(v['Paired','loss'])]+[signed(t('ExamMaps',tag,a,'Paired'),True) for a in ('Fixed','MSE','Flat')])
                continue
            tables['mapdata'].append([label,prompt,absolute(v['BF','loss']),absolute(v['Paired','loss'])]+[signed(t(code+'Maps',tag,a,'Paired')) for a in core[:-1]]+[signed(t(code+'Fidelity',tag,a,'Paired')) for a in ('MSE','Flat')])
            tables['msedata'].append([label,prompt]+[signed(t(code+'Maps',tag,a,'Paired'),True) for a in core[:-1]])
            if code=='Long':
                tables['longdata'].append([label]+[signed(t('LongGridloss',tag,'Clip4','Gain4'),True)]+[signed(t('LongRates',tag,'Pool',a),True) for a in ('Fixed','Head')])
            if (tag,code) in scores and ('AATC','loss') in v:
                tables['full'+code].append([label,absolute(v['BF','loss'])]+[absolute(v[a,'loss']) for a in external[:6]+['Paired']])
                tables['swap'+code].append([label]+[absolute(v[a,'loss']) for a in ['Paired','PMV','MKV','MixKVQ','CK','AK']])
                tables['codec'+code].append([label]+[signed(t(code+'Codecs',tag,a,'Paired')) for a in external[:8]])
                tables['KL'+code].append([label]+['%.2f'%(1000*v[a,'kl'].mean()) for a in external[:6]+core])
        if (tag,'Transfer') in scores:
            z=scores[tag,'Transfer']
            for key in ['loss','kl']:
                tables['transfer'+key].append([label]+[signed(t('Transfer'+cond+key,tag,u,'Gain')) for cond in ('Packed','Native') for u in ['Clip','Early','Late']]+[signed(t('InteractionV'+key,tag,'Packed','Native'))])
                tables['policy'+key].append([label]+[str(z['Packed',a,'n']) for a in ['KL','Key','Both']]+[signed(t('Policy'+key,tag,a,b),True) for a,b in [('Key','KL'),('Both','KL'),('Key','Gain')]])
        tables['blocked'].append([label]+[signed(t('BlockedFidelity',tag,nm,'Paired'),True) for nm in core[:-1]])
        if (tag,'Transfer') in scores:
            for key in ['loss','kl']:
                tables['split'+key].append([label]+[signed(t('TransferPacked'+key,tag,x,'Gain'),True) for x in ['Early','Late','Clip']])
        x=file(tag,'profile50')
        if x.exists():
            fits=read(x);assert len(fits)==3 and all(f['changes']=='0' for f in fits)
            tables['bench'].append([label]+[r'$%.2f\pm%.2f$'%(vec(fits,k).mean(),vec(fits,k).std(ddof=1)) for k in ['score','solver','seconds']]+['%.1f'%max(vec(fits,'peak_MiB'))])
        for code in ('Short','Long'):
            if (tag,code) not in scores:continue
            vals=scores[tag,code]
            if ('AK','loss') in vals:
                tables['shared'+code].append([label]+['%.2f'%(1000*vals[k,'kl'].mean()) for k in ('Paired','PMV','MKV','MixKVQ','CK','AK')])
                tables['fullkl'+code].append([label]+['%.2f'%(1000*vals[k,'kl'].mean()) for k in external[:6]+['Paired']])
            if (tag,code+'Refit') in scores:
                values=scores[tag,code+'Refit']
                for metric in ('loss','kl'):
                    tables['refit'+code+metric].append([label]+[signed(t(code+'Refit'+metric,tag,a,'Paired')) for a in ('ChanMix','CK','AATC','AK')]+[signed(t(code+'Shift'+metric,tag,a,'Plain')) for a in ('ChanMix','AATC')])
        f=file(tag,'cost50')
        if f.exists():
            x,=read(f)
            tables['costdata'].append([label]+[f"{float(x[z]):.2f}" for z in ['scores_seconds','dp_seconds','all_seconds','peak_MiB']])
    for fam in ('Math','UUID'):
        if (fam,'BF') not in scores:continue
        tables['taskdata'].append(['GSM8K' if fam=='Math' else 'RULER',len(scores[fam,'BF'])]+[int(scores[fam,a].sum()) for a in ['BF','Fixed','MSE','Flat','Paired']])
        for a in ['BF','Fixed','MSE','Flat']:
            v=t(fam,'mini','Paired',a)
            tables['switchdata'].append(['GSM8K' if fam=='Math' else 'RULER',a,int(scores[fam,a].sum()),int(scores[fam,'Paired'].sum()),v['wins'],v['losses'],signed(v),(r'$<0.001$' if v['holm']<.001 else f"{v['holm']:.3f}")])
    if ('Legacy','q25','loss','full') in samples:
        for a,k,how in [('native_kl','All attention reads','BF16 queries'),('native_sampled','Every 32nd read','BF16 queries'),('kl','Vocabulary KL','Compressed'),('loss','NLL','Compressed'),('klV','Vocabulary KL','BF16'),('lossV','NLL','BF16')]:
            z=t('Legacy','q25',a,'full')
            tables['legacydata'].append([k,how,signed(z,True),f"{z['holm']:.4f}"])
    for k,rows in tables.items():tex(k,rows)
    companion()

def companion():
    options=['BF','First','Raw','Flat','Paired','KIVI','D64','ChanMix','MixKVQ','AATC']
    def select(rows,**fields):return [r for r in rows if all(r[k]==str(y) for k,y in fields.items())]
    def col(rows,key,**fields):return vec(select(rows,**fields),key)
    counts=[];opening=[];bench=[];latency=[];tests=[]
    for tag,name in [('ll','Llama 3-8B'),('mis','Mistral-7B')]:
        rows=read(file(tag,'choice49'))
        methods=sorted(set(r['method'] for r in rows))
        y={nm:col(rows,'correct',method=nm) for nm in methods}
        assert all(len(z)==560 for z in y.values())
        for nm in methods:
            u=select(rows,method=nm);v=select(rows,method='Paired')
            assert [(x['sha'],x['item']) for x in u]==[(x['sha'],x['item']) for x in v]
            if nm!='Paired':
                dx=y['Paired']-y[nm]
                z=summarize(dx)
                tests.append(dict(model=tag,baseline=nm,p=mcnemar(z['wins'],z['losses']),**z))
        counts.append([name]+[int(y[z].sum()) for z in options])
        for bos,desc in enumerate(['Text','BOS']):
            x=read(file(tag,f'512_{bos}suffix49'))
            suf=[r['rest'] for r in select(x,method='BF')]
            if not bos:previous=suf
            assert previous==suf and len(suf)==128
            for count in [1,4]:
                def gain(train):
                    def loss(mode):return col(x,'loss',method=mode,fitkeep=count,train=train,keep=count)
                    return 1000*(loss('Flat')-loss('Mass')).mean()
                opening.append([name.split()[0].split('-')[0],desc,count,'$%+.2f$'%gain(0),'$%+.2f$'%gain(1)])
        data=read(file(tag,'bench43'))
        for b in [4,12]:
            row=[name.split()[0].split('-')[0],b]
            for mode in ['KIVI','First','Mass']:
                sample=col(data,'rate',method=mode,batch=b)
                assert len(sample)==5
                row.append(r'$%.1f\pm%.1f$'%(sample.mean(),sample.std(ddof=1)))
            for mode in ['BF','Mass']:
                values=col(data,'peak',method=mode,batch=b)
                row.append('%.2f'%(values.max()/2**30) if len(values) else r'$\ge %.2f$'%(int(data[0]['weights'])/2**30+b))
            bench.append(row)
    holm(tests);write('letters50',tests)
    assert [(x['model'],x['baseline']) for x in tests if x['holm']<.05]==[('ll','AATC')]
    for tag in ['mini','mis']:
        rows=read(file(tag,'runtime43'))
        for name in ['BF','KIVI','ChanMix','MixKVQ','AATC','D64','First','Paired','Pool']:
            row=[names[tag],dict(BF='BF16',First='Fixed').get(name,name)]
            for n in [512,8064]:
                for key in ['prefill','roundtrip','decode','total']:
                    z=1000*col(rows,key,T=n,method=name)
                    assert len(z)==5
                    row.append(round(z.mean()) if key!='total' else r'$%.0f\pm%.0f$'%(z.mean(),z.std(ddof=1)))
            latency.append(row)
    tex('runtime50',latency);tex('speed46',bench);tex('allchoice50',counts);tex('cross49',opening)
    for code in ['Short','Long']:
        path=out/('fullkl'+code+'.tex')
        if path.exists():(out/('v'+code.lower()+'50.tex')).write_bytes(('\n'.join(q.replace(' & ',' & 0.00 & ',1) for q in path.read_text().splitlines())+'\n').encode())
    x=read(file('mini','gsm50'))
    g=file('mini','extended8192_50')
    if g.exists():
        y=read(g)
        ix={(r['item'],r['method']):r for r in y}
        assert len(ix)==len(y)==sum(int(row['ended'])==0 for row in x)
        detail=[]
        for mode in ['BF','Fixed','MSE','Flat','Paired']:
            z=select(x,method=mode)
            censored=select(z,ended=0)
            reruns=[ix[r['item'],mode] for r in censored]
            for t,r in zip(censored,reruns):assert t['digest']==r['prefix'] and t['sha']==r['sha']
            acc=int(vec(z,'correct').sum());strict=int(col(z,'correct',ended=1).sum())
            detail.append(dict(method=mode,n=len(z),hit=acc,truncated=len(censored),strict=strict,extended=strict+int(vec(reruns,'correct').sum()),pending=len(select(reruns,ended=0))))
        write('extension50',detail)
    counts=[(tag,int((scores[tag,'Short']['Clip4','both']<scores[tag,'Short']['Gain4','both']).sum())) for tag in names]
    assert sum(x for tag,x in counts)==639


def audit():
    legacy()
    for tag in names:main_scores(tag)
    generation()
    extra_tests()
    process()
    display()
    write('layers50',layerdata)
if __name__=='__main__':audit()
