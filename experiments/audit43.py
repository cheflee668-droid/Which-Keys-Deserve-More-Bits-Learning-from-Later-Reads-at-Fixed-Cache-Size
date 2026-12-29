"CPU verification and paired analyses for the budget scope and rate experiments."
from pathlib import Path
import numpy as np,math,csv,sys
from collections import Counter
here=Path(__file__).resolve().parent
root=Path(sys.argv[1]) if len(sys.argv)>1 else here
base=here/'measure43'
old=root/'measure37'
dest=here/'generated43'
dest.mkdir(exist_ok=True)
def read(f):
    with f.open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))
def rows(t,k):return read(base/(t+'_'+k+'.csv'))
def subset(t,**d):return [x for x in t if all(x[k]==v for k,v in d.items())]
def vec(t,k):return np.array([float(x[k]) for x in t])
def tex(s,lines):
    if not lines:return
    assert len(set(map(len,lines)))==1 and all(str(w) for line in lines for w in line)
    (dest/(s+'.tex')).write_bytes(''.join((r'\addlinespace[2pt]'+'\n' if j and j%5==0 and s in ('main42','joint42','ctrl42','fixed42') else (r'\addlinespace[2pt]'+'\n' if (s=='swaps42' and j in [2,4,6]) or (s=='device43' and j==3) or (s=='runtime43' and j==9) else ''))+' & '.join(map(str,line))+r'\\'+'\n' for j,line in enumerate(lines)).encode())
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
TEMP=False

import dp43
models.update(q32='Qwen3-32B')
titles.update(Pool='Pool',Head2='Head 2',Layer2='Layer 2',Pool2='Pool 2',Head3='Head 3',Pool3='Pool 3',Head4='Head 4',Pool4='Pool 4',Fixed2='Uniform 2',Fixed3='Uniform 3',Fixed4='Uniform 4',RawHead2='MSE head',RawPool2='MSE pool',FlatHead2='Flat head',FlatPool2='Flat pool',LongHead2='8K head',LongPool2='8K pool',ref='BF16',KIVI='KIVI',HQQ='HQQ',sinkK='First K')
curves=[];meas={};keys={};choice=[];allq={}
def present(f):
    if not f.exists():
        if TEMP:return False
        raise FileNotFoundError(f)
    return True
for tag,model in models.items():
    with np.load(base/(tag+'_curves43.npz')) as v:
        c=v['costs'];check=float(v['check']);sha=str(v['sha'])
    assert check<.0005
    m=dp43.plans(c);d,h=m['Head2'].shape[:2]
    assert d==[28,28,32,36,32,64][list(models).index(tag)]
    def total(b):return np.take_along_axis(c[0,1],(b-1)[...,None],axis=-1).sum()
    def byl(b):return np.take_along_axis(c[0,1],(b-1)[...,None],axis=-1).sum((1,2,3))
    price=byl(m['FlatHead2'])-byl(m['Head2']);top=int(np.argmax(price))
    assert price.min()>-1e-5
    for name,y in m.items():
        r=int(name[-1])
        u=y.sum(2)-128*r
        assert u.sum()==0 and set(u.flat)<={-64,-32,0,32,64}
        t=total(y);first=total(m['Head'+str(r)])
        curves.append(dict(model=model,method=titles[name],cal_hash=sha,direct_error=check,top_index=top,price_share_pct=price[top]/price.sum()*100,net_bits_top=int(u[top].sum()),n=d*h,donors=(u<0).sum(),same=(u==0).sum(),borrowers=(u>0).sum(),bits_moved=u[u>0].sum(),pct_moved=u[u>0].sum()*100/y.sum(),cal_sum=t,vs_head_pct=100*(1-t/first)))
    for T,n in [(512,128),(8064,20)]:
        if not present(base/f'{tag}_{T}score43.csv'):continue
        by=batches(rows(tag,str(T)+'score43'),n)
        if tag!='q32':
            prev=batches(read(root/'measure42'/(tag+('_common42.csv' if n==128 else '_long42.csv'))),n)
            for k,j in [('BF','BF'),('Fixed2','First'),('Paired','Paired')]:
                assert all(all(a[s]==b[s] for s in ('panel','sha','prefixbytes','loss','kl')) for a,b in zip(by[k],prev[j])),(tag,k,n)
        assert set(by)==set(m)|{'BF'}|({'Paired'} if tag!='q32' else set())
        for k,rr in by.items():
            assert [a['panel'] for a in rr]==['Wiki']*(n//2)+['GSM']*(n//2)
            assert not vec(rr,'prefixbytes').astype(int).tolist().count(0)
            r=32 if k=='BF' else 5 if k=='Paired' else int(k[-1])+3
            assert np.all(vec(rr,'rate')==r) and np.all(vec(rr,'prefixbytes')==T*16*d*h*r)
        for metric in ['loss','kl']:
            x={k:vec(v,metric) for k,v in by.items()}
            assert np.isfinite(np.stack(list(x.values()))).all() and x['BF'].mean()<3.
            assert metric!='kl' or np.min(list(x.values()))>=-1.e-7
            meas[tag,T,metric]=x
            for k,y in x.items():
                for panel,sub in [('All',y),('Wiki',y[:n//2]),('GSM',y[n//2:])]:
                    summary(model,f'{panel} {T}',k,metric,sub)
            if metric=='kl':continue
            panel='Prefix '+str(T)
            fam='Scope '+str(T)
            test(fam,panel,model,metric,x,'Pool2',['Head2','Layer2','Fixed2','RawPool2','FlatPool2','LongPool2'])
            test(fam,panel,model,metric,x,'Layer2',['Head2'])
            test(fam,panel,model,metric,x,'Head2',['LongHead2','FlatHead2','RawHead2'])
            for r in ('3','4'):test(fam,panel,model,metric,x,'Pool'+r,['Head'+r,'Fixed'+r])
    if tag in ['ll','mis']:
        r=rows(tag,'choice43')
        q={k:sorted(subset(r,method=k),key=lambda row:int(row['item'])) for k in set(a['method'] for a in r)}
        assert len(q)==8 and len(set(a['item'] for a in q['Mass']))==280
        prev=sorted(subset(read(root/('measure39/ll_space39.csv' if tag=='ll' else 'measure38/mis_choice38.csv')),method='Mass'),key=lambda row:int(row['item']))
        assert [a['match'] for a in prev]==[a['match'] for a in q['Mass']],tag
        assert all([(a['item'],a['answer']) for a in rr]==[(a['item'],a['answer']) for a in prev] for rr in q.values())
        x={k:vec(rr,'match') for k,rr in q.items()};allq[tag]=x
        for k in sorted(x):summary(model,'MMLU-Pro',k,'accuracy',x[k])
        test('Scope MMLU','MMLU-Pro',model,'accuracy',x,'Pool2',['Mass','Head2','Layer2','RawPool2','FlatPool2','LongPool2'])
        test('Scope MMLU','MMLU-Pro',model,'accuracy',x,'Layer2',['Head2'])
        choice.append([model]+[int(x[k].sum()) for k in ('Mass','Head2','Layer2','Pool2','LongHead2','LongPool2','FlatPool2','RawPool2')])
adjust()
write('curves43',curves);write('scores43',scores);tex('exam43',choice)
pri=read(root/'generated42'/'tests42.csv')
joined=pri+tests;h=0
for i,t in enumerate(sorted(joined,key=lambda x:float(x['p']))):
    h=min(1.,max(h,(len(joined)-i)*float(t['p'])))
    t.update(holm_all=h,all_count=len(joined))
if not TEMP:assert len(joined)==1023 and len(tests)==182
write('tests43',joined)
def diff(T,m,a,b):
    r=subset(tests,model=m,family='Scope '+str(T),baseline=titles[a],method=titles[b])
    assert len(r)==1
    return r[0]
main=[];rate=[];cal=[];profile=[]
for tag,model in models.items():
    if (tag,8064,'loss') not in meas:continue
    rr=subset(curves,model=model,method='Pool 2')[0]
    profile.append([model,rr['n'],rr['donors'],rr['same'],rr['borrowers'],rr['top_index']+1,'%.1f'%rr['price_share_pct'],'%+d'%rr['net_bits_top'],'%.2f'%rr['pct_moved'],'%.2f'%rr['vs_head_pct']])
    def a(t,k):return meas[tag,t,'loss'][k]
    def ov(t,k):return (a(t,k)-a(t,'BF'))*1000
    def gap(t,k):return f'{ov(t,k).mean():.2f}'
    main.append([model,eff(diff(512,model,'Head2','Pool2'),False),eff(diff(512,model,'FlatPool2','Pool2'),False),eff(diff(8064,model,'Head2','Pool2'),False),eff(diff(8064,model,'FlatPool2','Pool2'),False)])
    for t in (512,8064):
        rate.append([model,f'{t:,}',stat(a(t,'BF'))]+[gap(t,k+str(j)) for j in (2,3,4) for k in ['Fixed','Head','Pool']])
        cal.append([model,f'{t:,}',eff(diff(t,model,'Head2','Pool2')),eff(diff(t,model,'RawPool2','Pool2')),eff(diff(t,model,'FlatPool2','Pool2')),eff(diff(t,model,'LongHead2','Head2')),eff(diff(t,model,'LongPool2','Pool2'))])
tex('scopeMain43',main);tex('rate43',rate);tex('calibration43',cal);tex('routing43',profile)
print('N',len(tests),'Holm',sum(t['holm']<.05 for t in tests),'all',sum(float(r['holm_all'])<.05 for r in joined))

# These are two paths. Common reconstruction has prefill and a 32-step tail.
# Packed decoding times only the 64-step block starting at 8,128.
timing=[];timedes=[];device=[];brief=[];mini=[]
def perf(tag,T,k,metric,y):
    timing.append(dict(model=models[tag],setting=T,method=titles[k],metric=metric,n=len(y),mean=y.mean(),sd=y.std(ddof=1),minimum=y.min(),maximum=y.max()))
for tag in ['mini','mis']:
    if not present(base/f'{tag}_runtime43.csv'):continue
    data=rows(tag,'runtime43')
    assert len(data)==90 and {r['steps'] for r in data}=={'32'}
    for k in ['BF','KIVI','ChanMix','MixKVQ','AATC','D64','First','Paired','Pool']:
        line=[models[tag],titles[k]]
        for T in [512,8064]:
            rr=subset(data,T=str(T),method=k)
            assert list(map(int,[r['trial'] for r in rr]))==list(range(5))
            assert np.allclose(sum(vec(rr,m) for m in ['prefill','roundtrip','decode']),vec(rr,'total'))
            for m in ['prefill','roundtrip','decode','total','peak']:
                y=vec(rr,m)
                if m=='peak':y=y/(2**30)
                else:y*=1000
                perf(tag,f'common {T}',k,'peak_GiB' if m=='peak' else m+'_ms',y)
                if m in ['prefill','roundtrip','decode']:line.append(round(y.mean()))
                elif m=='total':line.append(stat(y,0))
        timedes.append(line)
tex('runtime43',timedes)
for tag in ['ll','mis']:
    if not present(base/f'{tag}_bench43.csv'):continue
    data=rows(tag,'bench43');assert len(data)==55
    for b in [1,4,12]:
        cap=int(data[0]['device'])/2**30
        minimum=int(data[0]['weights'])/2**30+b
        assert (minimum>cap)==(b==12)
        line=[models[tag],b]
        for k in ['BF','KIVI','First','Mass']:
            rr=subset(data,batch=str(b),method=k)
            if b==12 and k=='BF':
                assert not rr
                line+=['infeasible',r'$\ge '+f'{minimum:.2f}'+'$'];continue
            assert len(rr)==5 and np.allclose(vec(rr,'rate')*vec(rr,'sec'),64*b)
            assert np.all(vec(rr,'payload')==b*2**30*(1 if k=='BF' else 5/32))
            assert vec(rr,'rel').max()<.04
            y=vec(rr,'rate');z=vec(rr,'peak')/2**30
            perf(tag,f'packed B{b}',k,'tokens_per_s',y);perf(tag,f'packed B{b}',k,'peak_GiB',z)
            line+=[stat(y,1),f'{z.max():.2f}']
        device.append(line)
        if b in (4,12):brief.append([('Llama' if tag=='ll' else 'Mistral'),b]+[line[i] for i in [4,6,8,9]])
for b in (1,4):
    rr=rows('mini','allcodec'+str(b));assert len(rr)==25
    line=[b]
    for k in ['ref','KIVI','HQQ','sinkK','Mass']:
        y=subset(rr,method=k);assert len(y)==5 and vec(y,'check').max()<.04
        assert np.allclose(vec(y,'throughput')*vec(y,'elapsed'),b*64)
        perf('mini',f'packed B{b}',k,'tokens_per_s',vec(y,'throughput'));line.append(stat(vec(y,'throughput'),1))
    mini.append(line)
tex('speed43',brief);tex('device43',device);tex('small43',mini);write('performance43',timing)
