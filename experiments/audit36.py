"""Paired comparisons. Run after verify.py. The stored KL panel means include all KV heads."""
from pathlib import Path
import numpy as np, csv,math,sys
root=Path(__file__).resolve().parent
src=root/'measure36'
out=root/'generated36'
out.mkdir(exist_ok=True)
def read(p):return list(csv.DictReader(p.open(encoding='utf-8-sig',newline='')))
def dump(name,rows):
    assert rows and all(all(str(v) and str(v)!='nan' for v in row.values()) for row in rows)
    with (out/(name+'.csv')).open('w',encoding='utf-8',newline='') as q:
        w=csv.DictWriter(q,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def tex(name,t):
    (out/(name+'.tex')).write_bytes(''.join(' & '.join(row)+r'\\'+'\n' for row in t).encode())
def adjust(rows):
    v=0
    for i,z in enumerate(sorted(rows,key=lambda s:s['p'])):
        v=max(v,min(1.,z['p']*(len(rows)-i)))
        z['holm']=v
def flip(A):
    n=len(A)
    obs=np.abs(A.sum(0))
    if n==12:
        s=1.-2*((np.arange(4096)[:,None]>>np.arange(12))&1)
        return (np.abs(s@A)>=obs-1.e-10).mean(0)
    rng=np.random.default_rng(32093+n);v=0
    for _ in range(25):
        s=rng.integers(0,2,(4000,n),dtype=np.int8)*2-1
        v=v+(np.abs(s@A)>=obs-1.e-10).sum(0)
    return (1+v)/100001
def vec(rows,k):return np.array([float(a[k]) for a in rows])
def sd(x,n=3):
    return '$'+f'{x.mean():.{n}f}'+r'\,\pm\,'+f'{x.std(ddof=1):.{n}f}'+'$'
def pstr(t):return f'{t:.4f}' if t>=.0001 else '$<0.0001$'
models={'mini':'Qwen2.5-1.5B','q25':'Qwen2.5-7B','ll':'Llama 3-8B','q38':'Qwen3-8B'}
papers=read(root/'generated32'/'pairs32.csv')
effects=read(root/'generated32'/'effects32.csv')
panels=['Original','Stories','Math','Exam','Long']
comparisons=[]; summary=[];headstats=[];main=[]
means={}
def analyze(kind,panel,m,Z,method,scale=1):
    for k,X in Z.items():
        summary.append(dict(metric=kind,panel=panel,model=m,method=k,n=len(X),mean=X.mean(),sd=X.std(ddof=1),variance=X.var(ddof=1)))
        means[kind,panel,m,k]=X
    base=[k for k in Z if k not in [method,'Native']]
    A=np.stack([scale*(Z[k]-Z[method]) for k in base],1)
    pv=flip(A)
    for k,x,p in zip(base,A.T,pv):
        comparisons.append(dict(metric=kind,panel=panel,model=m,writer=method,baseline=k,n=len(x),gain=x.mean(),sd=x.std(ddof=1),variance=x.var(ddof=1),wins=int((x>0).sum()),losses=int((x<0).sum()),p=p,without_best=(x.sum()-x.max())/(len(x)-1)))
for panel in panels:
    for tag,m in models.items():
        if panel=='Long':
            if not (src/(tag+'_tail.csv')).exists():continue
            S=read(src/(tag+'_tail.csv'))
            assert len(S)==24
            Z={k:vec(S,k) for k in ['First','Min','D64','Keys','Joint','Native']}
        else:
            S=[z for z in papers if z['panel']==panel and z['model']==m]
            Z={k:vec(S,v) for k,v in zip(['First','Min','D64','Keys','Joint','Native'],['sinkK','MSE','D64','Odds','Joint','ref'])}
        analyze('NLL',panel,m,Z,'Joint',1000)
        if panel in ['Math','Exam']:
            z=next(x for x in effects if x['model']==m and x['panel']==panel and x['baseline']=='D64')
            delta=(Z['D64']-Z['Joint'])*1000
            assert abs(delta.mean()-float(z['gain']))<1.e-7
            main.append([panel,m]+[sd(Z[k]) for k in ['First','Min','D64','Joint']]+[sd(delta,2),pstr(float(z['holm_flip']))])
        item=src/(tag+'_'+panel+'_kl.csv')
        if not item.exists():continue
        Q=read(item)
        L,H={'mini':(28,2),'q25':(28,4),'ll':(32,8),'q38':(36,8)}[tag]
        n=len(S);rep=2 if panel=='Original' else 1
        assert len(Q)==n*L*H*rep
        check=[(int(z['layer']),int(z['item']),int(z['head'])) for z in Q]
        assert check==[(i,j,h) for i in range(L) for j in range(n*rep) for h in range(H)]
        for lag in (['','1','8','32','96'] if panel=='Long' else ['']):
            Y={k:vec(Q,k+lag).reshape(L,n,rep,H).mean(2).transpose(1,0,2).reshape(n,L*H) for k in ('First','Min','D64','Keys')}
            metric='KL' if not lag else 'lag'+lag
            analyze(metric,panel,m,{k:v.mean(1) for k,v in Y.items()},'Keys')
            for base in ('First','Min','D64'):
                v=(Y[base]-Y['Keys']).mean(0)
                headstats.append(dict(metric=metric,panel=panel,model=m,baseline=base,heads=L*H,positive=int((v>0).sum()),mean=v.mean(),remove_best=(v.sum()-v.max())/(len(v)-1),max_layer=int(v.argmax()//H+1),max_head=int(v.argmax()%H+1)))
for kind,panel in set((z['metric'],z['panel']) for z in comparisons):
    if kind.startswith('lag'): continue
    adjust([z for z in comparisons if z['metric']==kind and z['panel']==panel])
adjust([z for z in comparisons if z['metric'].startswith('lag')])
dump('means36',summary);dump('effects36',comparisons)
tex('table36',main)
if headstats:dump('heads36',headstats)

def formatdiff(a):
    return '$'+f"{a['gain']:+.2f}"+r'\pm'+f"{a['sd']:.2f}"+('^{*}' if a['holm']<.05 else '')+'$'
for name in ['NLL','KL']:
    t=[]
    for panel in panels:
        for tag,m in models.items():
            meth='Joint' if name=='NLL' else 'Keys'
            if (name,panel,m,meth) not in means:continue
            t.append([panel,m]+[sd(means[name,panel,m,k],3 if name=='NLL' else 1) for k in (['First','Min','D64','Joint'] if name=='NLL' else ['First','Min','D64','Keys'])]+[pstr(next(x['holm'] for x in comparisons if x['panel']==panel and x['model']==m and x['metric']==name and x['baseline']==b)) for b in ('First','Min','D64')])
    if t:tex('grid'+name+'36',t)
full=[];stress=[];rout=[];screen=[];dense=[];arm=[];alloc=[]
for tag,m in models.items():
    if (src/(tag+'_screen.csv')).exists():
        u=read(src/(tag+'_screen.csv'))
        val=lambda k:vec(u,k).sum()/vec(u,'total').sum()
        by=lambda k:vec(u,k).reshape(-1,12).sum(0)/vec(u,'total').reshape(-1,12).sum(0)
        diff=100*(by('empirical')-by('uniform'))
        screen.append(dict(model=m,groups=int(vec(u,'groups').sum()),**{k:val(k) for k in ['uniform','empirical','uniformTotal','empiricalTotal','uniformAbs','empiricalAbs','endpoint','oracle']},capture_gain=diff.mean(),sd=diff.std(ddof=1),win=int((diff>0).sum())))
        mem=read(src/(tag+'_allocation.csv'))
        for b in mem:
            assert int(b['bytes'])==5120*{'mini':2,'q25':4,'ll':8,'q38':8}[tag]
            alloc.append(dict(model=m,**b))
    if (src/(tag+'_Exam_stress.csv')).exists():
        for panel in ['Math','Exam']:
            records=read(src/(tag+'_'+panel+'_stress.csv'))
            X={}
            A=[z for z in papers if z['panel']==panel and z['model']==m]
            for method in ['D16','D32','D64','Joint','MinJoint','noGate','omit']:
                b=sorted([z for z in records if z['method']==method],key=lambda z:int(z['item']))
                assert len(b)==96 and [x['source'] for x in b]==[x['source'] for x in A]
                X[method]=vec(b,'loss')
            check=max(abs(X[z]-vec(A,z)).max() for z in ('Joint','D64'))
            print(tag,panel,'max replay discrepancy',check)
            assert check<.00001
            if panel=='Math':tuned=min(('D16','D32','D64'),key=lambda z:X[z].mean())
            h=next(z for z in headstats if z['model']==m and z['panel']==panel and z['baseline']=='Min')
            full.append(dict(model=m,panel=panel,layer=h['max_layer'],head=h['max_head'],tuned=tuned,**{z:x.mean() for z,x in X.items()}))
            pairs=[('D16','Joint'),('D32','Joint'),('D64','Joint'),('MinJoint','Joint'),('noGate','Joint'),('D64','omit'),('omit','Joint')]
            dif=np.stack([(X[a]-X[b])*1000 for a,b in pairs],1)
            for (first,second),x,pr in zip(pairs,dif.T,flip(dif)):
                stress.append(dict(model=m,panel=panel,baseline=first,writer=second,gain=x.mean(),sd=x.std(ddof=1),wins=int((x>0).sum()),p=pr))
            if panel=='Exam':
                for wr in ['Joint','omit']:
                    x=(X[tuned]-X[wr])*1000
                    rout.append(dict(model=m,allocation=tuned,writer=wr,gain=x.mean(),sd=x.std(ddof=1),wins=int((x>0).sum()),p=flip(x[:,None])[0]))
    if (src/(tag+'_dense36.csv')).exists():
        b=read(src/(tag+'_dense36.csv'))
        Z={}
        for k in ['First','Min','Keys','Joint','D64']:
            y=sorted([x for x in b if x['mode']==k],key=lambda x:(int(x['doc']),int(x['bin'])))
            assert len(y)==768
            ids=[(x['sha'],x['answer'],x['depth']) for x in y]
            if k=='First':ref=ids
            assert ids==ref
            Z[k]=vec(y,'correct').reshape(48,16)
            arm.append(dict(model=m,method=k,greedy=int(Z[k].sum()),nll=vec(y,'nll').mean(),tail=vec(y,'tail')[::16].mean()))
        for policy in ['Keys','Joint']:
            for base in ['First','Min','D64']:
                x=100*(Z[policy]-Z[base]).mean(1)
                dense.append(dict(model=m,writer=policy,baseline=base,gain=x.mean(),sd=x.std(ddof=1),fixed=int((Z[policy]>Z[base]).sum()),lost=int((Z[policy]<Z[base]).sum()),p=flip(x[:,None])[0]))
if screen:
    dump('cdf36',screen);dump('memory36',alloc)
    tex('empirical36',[[z['model']]+[f"{z[k]*100:.2f}" for k in ['endpoint','uniform','empirical','oracle','uniformAbs','empiricalAbs']]+[f"{z[k]:.3f}" for k in ['uniformTotal','empiricalTotal']] for z in screen])
if full:
    for panel in ['Math','Exam']:adjust([z for z in stress if z['panel']==panel])
    adjust(rout);dump('stress36',stress);dump('rates36',full);dump('selected36',rout)
    tt=[]
    for z in full:
        m=z['model'];pn=z['panel']
        def entry(a,b):return formatdiff(next(x for x in stress if x['panel']==pn and x['model']==m and x['baseline']==a and x['writer']==b))
        tt.append([pn,m]+[f"{z[k]:.4f}" for k in ['D16','D32','D64','Joint']]+[entry('MinJoint','Joint'),entry('noGate','Joint'),str(z['layer'])+'/'+str(z['head']),entry('D64','omit')])
    tex('ablation36',tt)
if dense:
    adjust(dense);dump('dense36',dense);dump('recall36',arm)
if headstats:
    tt=[]
    for tag,m in models.items():
        for base in ['First','Min','D64']:
            matches=[x for x in comparisons if x['model']==m and x['metric'].startswith('lag') and x['baseline']==base]
            if matches:tt.append([m,base]+[formatdiff(x) for x in matches])
    if tt:tex('lag36',tt)

# Pair each point with the sample SD of sequence-level differences.
curve=[]
for tag,m,start,scale in [('mini','Qwen2.5-1.5B',1.39,1),('q25','Qwen2.5-7B',4.988,1),('ll','Llama 3-8B',8.586,1.145),('q38','Qwen3-8B',12.644,1.285)]:
    z=[t for t in comparisons if t['metric'].startswith('lag') and t['model']==m and t['baseline']=='Min']
    if not z:continue
    assert [t['metric'] for t in z]==['lag1','lag8','lag32','lag96']
    curve.append(r'\readerlag{%s}{%s}{%s}'%(start,scale,','.join("%.5f/%.5f"%(t["gain"],t["sd"]) for t in z)))
(out/'lagpoints36.tex').write_bytes(('\n'.join(curve)+'\n').encode())

hybrid=[];ht=[]
for tag,m in models.items():
    for panel in ('Math','Exam'):
        if not (src/(tag+'_'+panel+'_combo.csv')).exists() or not (src/(tag+'_'+panel+'_stress.csv')).exists():continue
        items=read(src/(tag+'_'+panel+'_combo.csv'))+read(src/(tag+'_'+panel+'_stress.csv'))
        A=[z for z in papers if z['panel']==panel and z['model']==m]
        X={}
        for method in ['D32fixed','D32mixed','D32','Joint']:
            b=sorted([z for z in items if z['method']==method],key=lambda z:int(z['item']))
            assert len(b)==96 and [x['source'] for x in b]==[x['source'] for x in A]
            X[method]=vec(b,'loss')
        pairs=[('D32','D32fixed'),('D32fixed','D32mixed'),('D32','D32mixed'),('Joint','D32mixed')]
        dif=np.stack([(X[a]-X[b])*1000 for a,b in pairs],1)
        for (first,second),x,pr in zip(pairs,dif.T,flip(dif)):
            hybrid.append(dict(model=m,panel=panel,baseline=first,writer=second,baseline_mean=X[first].mean(),writer_mean=X[second].mean(),baseline_sd=X[first].std(ddof=1),writer_sd=X[second].std(ddof=1),gain=x.mean(),sd=x.std(ddof=1),wins=int((x>0).sum()),p=pr))
if hybrid:
    for panel in ['Math','Exam']:
        adjust([z for z in hybrid if z['panel']==panel])
        for tag,m in models.items():
            z=[x for x in hybrid if x['panel']==panel and x['model']==m]
            if z:ht.append([panel,m,f"{z[0]['writer_mean']:.5f}",f"{z[1]['writer_mean']:.5f}"]+[formatdiff(x) for x in z])
    dump('combo36',hybrid);tex('hybrid36',ht)
if dense:
    tt=[]
    for m in dict.fromkeys(x['model'] for x in dense):
        b=[x for x in arm if x['model']==m]
        for label in ['Keys','Joint']:
            a=next(x for x in b if x['method']==label)
            z=[x for x in dense if x['writer']==label and x['model']==m]
            tt.append([m,label,str(a['greedy'])]+[str(x['greedy']) for x in b[:2]+b[-1:]]+[formatdiff(x) for x in z])
    tex('dense36',tt)
if alloc:
    t=[]
    for tag,m in models.items():
        b=[z for z in alloc if z['model']==m]
        if not b:continue
        assert [z['method'] for z in b]==['sinkK','MSE','Odds','Joint']
        assert all(int(z['live'])==int(z['bytes']) for z in b)
        times=read(root/'measure32'/(tag+'_write32.csv'))
        us=lambda k:sd(vec([z for z in times if z['mode']==k],'per_us'),1)
        t.append([m,str(int(b[0]['bytes'])//1024),str(int(b[-1]['querybytes'])//1024)]+[f"{int(z['peak'])/1048576:.2f}" for z in b]+[us(k) for k in ['sinkK','Joint','D64']])
    tex('alloc36',t)

precision=[]
for tag in ['q25','q38']:
    for length,docs,qs in [(8192,48,16),(32768,12,8)]:
        if length==8192:
            if not (src/(tag+'_dense36.csv')).exists():continue
            a=read(src/(tag+'_dense36.csv'))
        else:a=read(root/'measure32'/(tag+'_needle32.csv'))
        def select(k):
            return sorted((z for z in a if z['mode']==k),key=lambda z:(int(z['doc']),int(z['bin'])))
        l,r=map(select,('Keys','First') if length==8192 else ('Odds','sinkK'))
        assert len(l)==len(r)==docs*qs and all(x['sha']==y['sha'] and x['answer']==y['answer'] for x,y in zip(l,r))
        diff=100*(vec(l,'correct')-vec(r,'correct')).reshape(docs,qs).mean(1)
        rng=np.random.default_rng(36982+docs)
        ix=rng.integers(0,docs//2,(100000,docs))
        ix[:,docs//2:]+=docs//2
        stat=diff[ix].mean(1)
        precision.append(dict(model=models[tag],length=length,n=docs,accuracy_gain=diff.mean(),sd=diff.std(ddof=1),lower05=np.percentile(stat,5),lower0125=np.percentile(stat,1.25)))
if precision:dump('resolution36',precision)
