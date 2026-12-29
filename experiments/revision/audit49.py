"""CPU verification for the sequence-opening and answer-margin experiments."""
import csv, sys, math, hashlib
from pathlib import Path
import numpy as np
from collections import defaultdict, Counter
base=Path(__file__).resolve().parent
import argparse
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--raw', type=Path, help='use a fresh directory of GPU outputs')
args = parser.parse_args()
old = base.parent
reference = base/'generated49'
raw = args.raw if args.raw else base/'measure49'
out = old.parent/'build'/('revision-fresh' if args.raw else 'revision')
out.mkdir(exist_ok=True, parents=True)

def read(f):
    with f.open(encoding='utf-8-sig',newline='') as s:return list(csv.DictReader(s))
def save(f,rows):
    with (out/(f+'.csv')).open('w',encoding='utf-8',newline='') as s:
        wr=csv.DictWriter(s,fieldnames=list(rows[0]),lineterminator='\n');wr.writeheader();wr.writerows(rows)
def tex(f,rows):
    (out/(f+'.tex')).write_bytes((''.join(' & '.join(map(str,r))+r'\\'+'\n' for r in rows)).encode('utf-8'))
models=dict(mini='Qwen2.5-1.5B',q25='Qwen2.5-7B',ll='Llama 3-8B',q38='Qwen3-8B',mis='Mistral-7B')
focus=dict(ll='Llama',mis='Mistral')
def holm(rows):
    n=len(rows);x=0
    for j,row in enumerate(sorted(rows,key=lambda r:r['p'])):
        x=max(x,min(1,row['p']*(n-j)));row.update(holm=x,family_n=n)
def signflip(x):
    x=np.asarray(x,dtype=float);n=len(x);target=abs(x.sum())-1e-10
    if n<=20:
        vals=np.zeros(1)
        for a in x:vals=np.concatenate([vals-a,vals+a])
        return float(np.mean(np.abs(vals)>=target))
    rng=np.random.default_rng(491906)
    tally=0
    for i in range(100):
        Z=rng.integers(0,2,(1000,n),dtype=np.int8)*2-1
        tally+=int((np.abs(np.einsum('ij,j->i',Z,x))>=target).sum())
    return (tally+1)/100001
def summary(x):
    return dict(n=len(x),mean=float(x.mean()),sd=float(x.std(ddof=1)),p=signflip(x))
def exact(a,b):
    n=a+b
    return min(1.,2*sum(math.comb(n,j) for j in range(min(a,b)+1))/(1<<n))
def delta(t,sd=True):
    return '$%+.2f'%t['mean']+(r'\pm%.2f'%t['sd'] if sd else '')+('^{*}' if t['holm']<.05 else '')+'$'
def main_table():
    src=(old/'published42'/'main42.tex').read_text(encoding='utf8').splitlines()
    rows=[];full=[]
    for row in src:
        if '&' not in row:rows.append(row);continue
        T,model=map(str.strip,row.split('&')[:2])
        tag=next(t for t,n in models.items() if n==model)
        name='common42' if T=='512' else 'long42'
        a=read(old/'measure42'/f'{tag}_{name}.csv')
        vals={m:{x['sha']:float(x['loss']) for x in a if x['method']==m} for m in ('MixKVQ','MK','Paired','AK','First','Flat','Raw','AATC')}
        def gap(m):return 1000*np.array([vals[m][k]-x for k,x in vals['Paired'].items()])
        assert len(vals['Paired'])==(128 if T=='512' else 20)
        for m in vals:
            x=gap(m)
            full.append(dict(model=model,prefix=T,method=m,mean=x.mean(),sd=x.std(ddof=1)))
        assert abs(gap('MK').mean()-float(row.split('&')[-2].strip().split('$')[1].split('^')[0]))<.00501
        rows.append(row[:-2]+' & $%+.2f$'%gap('MixKVQ').mean()+r'\\')
    assert len(full)==80
    save('external49',full)
    (out/'matched49.tex').write_bytes(('\n'.join(rows)+'\n').encode())
    choices=[]
    for line in (old/'published39'/'direct39.tex').read_text(encoding='utf8').splitlines():
        f=[x.strip() for x in line.split('&')]
        if f[0]=='Choice':choices.append([f[1]]+[f[i] for i in [2,3,4,6,8,11]])
    assert len(choices)==5
    tex('zero49',choices)
def calibration():
    rows=[]
    for tag,model in focus.items():
        a=read(raw/f'{tag}_profile49.csv');assert len(a)==128
        y=read(raw/f'{tag}_layout49.csv')
        assert len(y)==32*8*12
        assert all(len(x['bits'])==129 and sum(map(int,x['bits'][1:]))==256 for x in y)
        for bos in (0,1):
            for k in (1,4):
                subset=[x for x in a if int(x['bos'])==bos and int(x['keep'])==k]
                assert len(subset)==32
                peak=max(subset,key=lambda x:float(x['price']))
                means={k:np.mean([float(x[k]) for x in subset]) for k in ['p0','p13','p463','mass']}
                prices=np.array([float(x['price']) for x in subset])
                assert prices.min()>-1e-8
                rows.append(dict(model=model,bos=bos,keep=k,layer=1+int(peak['layer']),price=prices.sum(),
                    price2=prices[1],peakshare=prices.max()/prices.sum(),**means))
    save('cal49',rows)
    print('calibration',[(x['model'],x['bos'],x['keep'],x['layer'],round(x['price'],3),round(x['p13'],4)) for x in rows])
def prefixes():
    records=[];effects=[];interactions=[];summaries=[];match=[];cross=[];domains=[]
    for tag,model in focus.items():
        for T in (512,8064):
            n=128 if T==512 else 20
            state={}
            short='common42' if T==512 else 'long42'
            prior=read(old/'measure42'/f'{tag}_{short}.csv')
            lookup={(x['sha'],x['method']):float(x['loss']) for x in prior}
            prior_checks=defaultdict(list)
            for bos in [0,1]:
                rr=read(raw/f'{tag}_{T}_{bos}suffix49.csv')
                assert len(rr)==n*(15 if T==512 else 11)
                keys=sorted({(x['panel'],int(x['item'])) for x in rr})
                assert len(keys)==n
                ordered={}
                for x in rr:
                    method=x['method'];train,fit,k=map(int,(x['train'],x['fitkeep'],x['keep']))
                    assert int(x['T'])==T and int(x['bos'])==bos
                    assert int(x['prefixbytes'])==256*(T*(512 if k==0 else 80)+max(k-1,0)*256)
                    key=x['panel'],int(x['item'])
                    if key in state:assert x['rest']==state[key]
                    state[key]=x['rest']
                    name=(method,train,fit,k)
                    rec=ordered.setdefault(name,{})
                    assert key not in rec
                    rec[key]=x
                    if bos==0 and (k==0 or k==1 and (method=='First' or train==0)):
                        s='Paired' if method=='Mass' else method
                        prior_checks[s].append(float(x['loss'])-lookup[x['sha'],s])
                for name,d in ordered.items():
                    assert sorted(d)==keys
                    for metric in ['loss','kl','correct','flips']:
                        v=np.array([float(d[u][metric]) for u in keys])
                        if metric=='correct' or metric=='flips':v*=100/128
                        summaries.append(dict(model=model,T=T,bos=bos,keep=name[-1],method=name[0],train=name[1],fitkeep=name[2],metric=metric,n=n,mean=v.mean(),sd=v.std(ddof=1)))
                        for panel in ('Wiki','GSM'):
                            y=v[[k[0]==panel for k in keys]]
                            domains.append(dict(model=model,T=T,bos=bos,keep=name[-1],method=name[0],train=name[1],fitkeep=name[2],metric=metric,panel=panel,n=len(y),mean=y.mean(),sd=y.std(ddof=1)))
                        d[metric]=v
                def y(m,k,tr=None,fit=None,met='loss'):
                    if m in ('BF','First'):tr,fit=-1,0
                    return ordered[m,bos if tr==None else tr,k if fit==None else fit,k][met]
                def gap(k,tr=None,fit=None):return 1000*(y('Flat',k,tr,fit)-y('Mass',k,tr,fit))
                def interact(test,diff):
                    rec=dict(model=model,T=T,bos=bos,test=test,**summary(diff))
                    interactions.append(rec)
                    return rec
                fixed=interact('Protection only',gap(1)-gap(4,fit=1))
                refit=interact('Refit',gap(4)-gap(4,fit=1))
                if T==512:
                    for k in (1,4):
                        cross.append([model,'BOS' if bos else 'Text',k,'$%+.2f$'%gap(k,tr=0).mean(),'$%+.2f$'%gap(k,tr=1).mean()])
                for k in (1,4):
                    base=y('Mass',k)
                    rec={}
                    for ctrl in ('First','Raw','Flat'):
                        x=1000*(y(ctrl,k)-base)
                        rec[ctrl]=dict(model=model,T=T,bos=bos,keep=k,baseline=ctrl,**summary(x))
                        effects.append(rec[ctrl])
                    records.append((model,T,bos,k,y('BF',0).mean(),base.mean(),rec,1000*(y('Flat',k,met='kl')-y('Mass',k,met='kl')).mean(),gap(4,fit=1).mean(),fixed,refit))
                if bos==0:orig=gap(1)
                else:
                    interact('Matched BOS',orig-gap(1))
                    if T==512:
                        raw0=[x for x in cross if x[:3]==[model,'Text',1]][0]
                        assert abs(float(raw0[3][1:-1])-orig.mean())<.006
            for method,d in prior_checks.items():
                assert len(d)==n
                match.append(dict(model=model,T=T,method=method,max_abs=max(map(abs,d)),mean=np.mean(d)))
    holm(effects);holm(interactions)
    save('prefix49',summaries);save('prefix_by_source49',domains)
    save('effects49',effects);save('interactions49',interactions);save('match49',match)
    major=[];details=[];fixedrows=[]
    for model,T,bos,k,bf,b,rec,kl,frozen,fix,refit in records:
        desc='BOS' if bos else 'Text'
        if T==512:
            major.append([model,desc,k,delta(rec['First'],False),delta(rec['Raw'],False),delta(rec['Flat'],False)])
        if k==1:fixedrows.append([model,T,desc,delta(rec['Flat'],False),'$%+.2f$'%frozen,delta(fix),delta(refit)])
        details.append([model,T,desc,k,'%.4f'%bf,'%.4f'%b,delta(rec['First']),delta(rec['Raw']),delta(rec['Flat']),'$%+.2f$'%kl])
    tex('opening49',major);tex('detail49',details);tex('fixed49',fixedrows);tex('cross49',cross)
    print('base replay max discrepancy in nats',max(x['max_abs'] for x in match))
    print('matched start effect',[(x['model'],x['T'],x['mean'],x['holm']) for x in interactions if x['test']=='Matched BOS'])
def rolling():
    changes=[];summaries=[];check=[];interaction=[];rows=[];directions=[]
    for tag,model in focus.items():
        a=read(raw/f'{tag}_rolling49.csv')
        assert len(a)==128*16
        archive=read(old/'measure38'/f'{tag}_held38.csv')+read(old/'measure40'/f'{tag}_exam40.csv')
        previous={(r['method'],int(r['item'])):float(r['loss']) for r in archive}
        ids={}
        def get(b,k,m,field):
            s=sorted([x for x in a if (int(x['bos']),int(x['keep']),x['method'])==(b,k,m)],key=lambda x:int(x['item']))
            assert [int(x['item']) for x in s]==list(range(96,224))
            for x in s:
                assert ids.setdefault(x['item'],x['sha'])==x['sha']
            return np.array([float(x[field]) for x in s])
        for b in (0,1):
            for k in (1,4):
                v={}
                for m in ['Mass','First','Raw','Flat']:
                    x=get(b,k,m,'loss')
                    v[m]=x
                    hit=get(b,k,m,'hits')/447
                    summaries.append(dict(model=model,bos=b,keep=k,method=m,n=len(x),mean=x.mean(),sd=x.std(ddof=1),acc=hit.mean(),acc_sd=hit.std(ddof=1)))
                    if not b and k==1:
                        p=np.array([previous['sinkK' if m=='First' else m,i] for i in range(96,224)])
                        check.append(dict(model=model,method=m,mean_drift=1000*(x-p).mean(),max_abs=abs(x-p).max()))
                entries=[]
                for m in ['First','Raw','Flat']:
                    z=1000*(v[m]-v['Mass'])
                    test=dict(model=model,bos=b,keep=k,baseline=m,**summary(z))
                    changes.append(test);entries.append(test)
                directions.append([model,'BOS' if b else 'Text',k,r'$%.4f\pm%.4f$'%(v['Mass'].mean(),v['Mass'].std(ddof=1)),*entries])
                if b==0 and k==1:ref=z.copy()
                else:interaction.append(dict(model=model,bos=b,keep=k,**summary(ref-z)))
    holm(changes);holm(interaction)
    for name,items in [('rolling49',summaries),('rolling_effects49',changes),('rolling_interactions49',interaction),('rolling_match49',check)]:save(name,items)
    tex('rolling49',[r[:4]+[delta(c) for c in r[4:]] for r in directions])
    print('exam drift',[(x['model'],x['method'],round(x['mean_drift'],5)) for x in check])
def attention():
    rows=[];tests=[];table=[];data=[]
    for tag,model in focus.items():
        x=read(raw/f'{tag}_attnpaired49.csv')
        assert len(x)==2*24*32
        arch=read(old/'measure41'/f'{tag}_sites41.csv')
        prev=np.array([float(d['flat'])-float(d['paired']) for d in sorted([d for d in arch if d['panel']=='Wiki'],key=lambda d:(int(d['layer']),int(d['item'])))])
        for b in [0,1]:
            v=sorted([a for a in x if int(a['bos'])==b],key=lambda d:(int(d['layer']),int(d['item'])))
            assert [(int(a['layer']),int(a['item'])) for a in v]==[(i,j)for i in range(32) for j in range(24)]
            m={k:np.array([float(d[k]) for d in v]).reshape(32,24) for k in ('native','restore4','restore64','refit4','p0','p13','p463','sealed')}
            if not b:
                assert np.max(np.abs(m['native'].ravel()-prev))<1e-8
            z={k:1000*m[k].mean(0) for k in ('native','restore4','restore64','refit4')}
            for i in range(32):
                data.append(dict(model=model,bos=b,layer=i+1,**{k:w[i].mean() for k,w in m.items()}))
            short=[model,'BOS' if b else 'Text']
            for name in ('native','restore4','restore64','refit4'):
                t=dict(model=model,bos=b,condition=name,**summary(z[name]))
                tests.append(t);short.append(t)
            table.append(short)
            x0=m['native'].mean(1)
            rows.append(dict(model=model,bos=b,layer2_gain=1000*x0[1],top=1+int(np.argmax(x0)),
                p0=m['p0'][1].mean(),p13=m['p13'][1].mean(),p463=m['p463'][1].mean(),sealed=m['sealed'][1].mean()))
    holm(tests)
    save('attn49',tests);save('layers49',data);save('sites49',rows)
    tex('attn49',[r[:2]+[delta(t) for t in r[2:]] for r in table])
    print('layer peaks',[(x['model'],x['bos'],x['top'],round(x['layer2_gain'],3)) for x in rows])
def binary():
    tests=[];table=[];rawstats=[]
    for tag,model in focus.items():
        baseobs=read(raw/f'{tag}_rolling49.csv')
        obs=read(raw/f'{tag}_binary49.csv')
        maps=read(raw/f'{tag}_binarymap49.csv')
        assert len(maps)==512 and len(obs)==512
        original=read(raw/f'{tag}_layout49.csv')
        oldouter=read(old/'measure38'/f'{tag}_ablate38.csv')
        for bos in (0,1):
            def arr(rows,rule):
                cells=sorted([x for x in rows if int(x.get('bos','0'))==bos and int(x.get('keep','1'))==1 and x['method']==rule],key=lambda d:int(d['item']))
                assert [int(c['item']) for c in cells]==list(range(96,224))
                if rows is not oldouter:assert [c['sha'] for c in cells]==sha
                return np.array([float(c['loss']) for c in cells])
            sha=[x['sha'] for x in obs if int(x['bos'])==bos and x['method']=='Refit']
            mean=arr(baseobs,'Mass');first=arr(baseobs,'First')
            frozen=arr(obs,'Frozen');fit=arr(obs,'Refit')
            if not bos:
                delta0=frozen-arr(oldouter,'Outer')
                print('fixed endpoint drift',tag,float(abs(delta0).max()))
            hist=[]
            for m in [original,maps]:
                w=np.array([list(map(int,x['bits'][1:])) for x in m if int(x['bos'])==bos and int(x.get('keep',1))==1 and x.get('rule','Mass')=='Mass'])
                assert w.shape==(256,128) and (w.sum(1)==256).all()
                hist.append(100*(w==1).mean())
            r=[model,'BOS' if bos else 'Text','%.1f'%hist[0],'%.1f'%hist[1]]
            for method,a in [('First',first),('Means',mean),('Frozen',frozen),('Refit',fit)]:
                rawstats.append(dict(model=model,bos=bos,method=method,mean=a.mean(),sd=a.std(ddof=1)))
            for what,diff in [('Frozen minus means',frozen-mean),('Refit minus means',fit-mean),('First minus refit',first-fit)]:
                st=dict(model=model,bos=bos,contrast=what,**summary(1000*diff))
                tests.append(st);r.append(st)
            table.append(r)
    holm(tests)
    tex('binary49',[r[:4]+[delta(t)for t in r[4:]] for r in table])
    save('binary49',rawstats);save('binarytests49',tests)
def choices():
    summaryrows=[];tests=[];decisions=[];paired=[];margins=[];identity=None
    names=['BF','First','Raw','Flat','Paired','KIVI','D64','ChanMix','MixKVQ','AATC','AK','MXV']
    labels=['BF16','First K','MSE','Flat','Paired','KIVI','D64','ChanMix','MixKVQ','AATC',r'AATC$_{\mathrm S}$',r'MixKVQ$_{\mathrm S}$']
    data={}
    for tag,model in focus.items():
        x=read(raw/f'{tag}_choice49.csv')
        assert len(x)==560*len(names)
        cols={m:sorted([d for d in x if d['method']==m],key=lambda t:int(t['item'])) for m in names}
        ids=[(r['item'],r['target'],r['subject']) for r in cols['BF']]
        if identity==None:identity=ids
        assert identity==ids and len(set(i[0] for i in ids))==560
        assert all(513<=int(r['n'])<=576 for r in x)
        assert sorted(Counter(i[2] for i in ids).values())==[40]*14
        assert not {str(r['item']) for r in read(old/'measure39'/f'{tag}_kletter39.csv')}&{k[0] for k in ids}
        target=np.array([int(q[1]) for q in ids])
        val={}
        for name,v in cols.items():
            assert [q['sha'] for q in v]==[q['sha'] for q in cols['BF']]
            lp=np.array([list(map(float,r['logprob'].split())) for r in v])
            assert lp.shape==(560,10) and np.isfinite(lp).all()
            prob=np.exp(lp)
            assert np.allclose(prob.sum(1),1)
            idx=prob.argmax(1)
            good=(idx==target).astype(int)
            loss=-lp[np.arange(560),target]
            assert np.array_equal(good,[int(r['correct']) for r in v])
            assert np.allclose(loss,[float(r['loss']) for r in v])
            val[name]=(good,loss,lp,idx)
        for name in names:
            good,loss,lp,idx=val[name]
            acc,nll,after,newidx=val['Paired']
            delta0=acc-good;win=int((delta0>0).sum());lose=int((delta0<0).sum())
            p=np.exp(lp)
            kl=np.maximum(0,(p*(lp-after)).sum(1))
            margin=np.diff(np.sort(p,1)[:,-2:],axis=1).ravel()
            safe=margin>np.sqrt(2*kl)
            assert not (safe&(idx!=newidx)).any()
            gain=loss-nll
            same=idx==newidx
            row=dict(model=model,method=name,n=560,hits=int(good.sum()),loss=loss.mean(),loss_sd=loss.std(ddof=1),
                kl_to_paired=1000*kl.mean(),certified=int(safe.sum()),same=int(same.sum()),fixed=win,broken=lose,
                changed_both_wrong=int((~same).sum()-win-lose),loss_gain_same=1000*np.mean(same*gain),
                loss_gain_change=1000*np.mean((~same)*gain))
            summaryrows.append(row);data[model,name]=row
            if name=='Paired':continue
            st=dict(model=model,baseline=name,**summary(1000*gain))
            dec=dict(model=model,baseline=name,n=len(good),mean=100*delta0.mean(),sd=100*delta0.std(ddof=1),p=exact(win,lose))
            tests.append(st);decisions.append(dec)
            if name in ('First','Raw','Flat'):
                margins.append([model,labels[names.index(name)],int(safe.sum()),int(same.sum()),win,lose,row['changed_both_wrong'],
                    '$%+.2f$'%row['loss_gain_same'],'$%+.2f$'%row['loss_gain_change']])
    for rows in (tests,decisions):holm(rows)
    save('task49',summaryrows);save('letterloss49',tests);save('accuracy49',decisions)
    tex('margins49',margins)
    detailed=[]
    for name,title in zip(names,labels):
        rr=[title]
        for model in focus.values():
            row=data[model,name]
            v=[str(row['hits']),r'$%.3f\pm%.3f$'%(row['loss'],row['loss_sd'])]
            if name=='Paired':v+=['$0.00$','$0.00$']
            else:
                for rows in [decisions,tests]:
                    st,=[r for r in rows if r['model']==model and r['baseline']==name]
                    v.append(delta(st))
            rr.extend(v)
        detailed.append(rr)
    tex('task49',detailed)
    for model in focus.values():
        paired.append([model]+[data[model,n]['hits'] for n in ('BF','First','Raw','Flat','Paired')])
    tex('choice49',paired)
    tex('externalhits49',[[model]+[data[model,n]['hits'] for n in ('KIVI','D64','ChanMix','MixKVQ','AATC')] for model in focus.values()])
    print('Holm',[(x['model'],x['baseline'],x['mean'],x['holm']) for x in decisions+tests if x['holm']<.05])
def verify_inputs():
    files = read(base/'manifest49.csv')
    assert len(files) == 24
    for x in files:
        content = (raw / x['file']).read_bytes()
        assert len(content) == int(x['bytes'])
        assert hashlib.sha256(content).hexdigest() == x['sha256'], x['file']
    print('Verified all 24 measurement files')

def rounding():
    rows=[]
    for tag,model in focus.items():
        archive={int(x['item']):float(x['loss']) for x in read(old/'measure38'/f'{tag}_held38.csv') if x['method']=='sinkK'}
        midpoint=read(raw/f'{tag}_first49.csv')
        integer=read(raw/f'{tag}_rolling49.csv')
        for b in (0,1):
            for k in (1,4):
                def select(data):
                    items=[x for x in data if int(x['bos'])==b and int(x['keep'])==k and x['method']=='First']
                    assert len(items)==128
                    return sorted(items,key=lambda x:int(x['item']))
                a,c=map(select,(midpoint,integer))
                assert [(x['item'],x['sha']) for x in a]==[(x['item'],x['sha']) for x in c]
                if (b,k)==(0,1):
                    assert all(float(x['loss'])==archive[int(x['item'])] for x in a)
                diff=np.array([float(y['loss'])-float(x['loss']) for x,y in zip(a,c)])
                rows.append(dict(model=model,bos=b,keep=k,mean_mnat=1000*diff.mean(),max_abs_nat=abs(diff).max()))
    save('rounding49',rows)
    assert all(float(x['max_abs'])==0 for x in read(out/'rolling_match49.csv') if x['method']!='First')
    assert all(float(x['max_abs'])==0 for x in read(out/'match49.csv'))

def compare_tables():
    def equal(a, b):
        if a == b:
            return True
        try:
            return math.isclose(float(a), float(b), rel_tol=5e-9, abs_tol=5e-9)
        except ValueError:
            return False

    tables = sorted(reference.glob('*.tex'))
    summaries = sorted(reference.glob('*.csv'))
    assert len(tables) == 13 and len(summaries) == 20
    for f in tables:
        assert f.read_bytes() == (out/f.name).read_bytes(), f.name
    for f in summaries:
        a, b = read(f), read(out/f.name)
        assert len(a) == len(b), f.name
        for i, (x, y) in enumerate(zip(a, b)):
            assert x.keys() == y.keys() and all(equal(x[k], y[k]) for k in x), (f.name, i)
    print("Verified 13 LaTeX inputs and 20 numerical summaries.")


if __name__ == '__main__':
    if not __debug__:
        parser.error('Run without Python optimization to enable consistency checks.')
    if not args.raw:
        verify_inputs()
    main_table()
    calibration()
    prefixes()
    choices()
    rolling()
    attention()
    binary()
    rounding()
    if not args.raw:
        compare_tables()
