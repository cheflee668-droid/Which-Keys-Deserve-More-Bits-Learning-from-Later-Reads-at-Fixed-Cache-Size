
"Paired effects for the sink, attention-mass and task studies. Run after audit36."
from pathlib import Path
from collections import Counter
import math,numpy as np,csv,sys
here=Path(__file__).resolve().parent
root=Path(sys.argv[1]) if len(sys.argv)>1 else here
dest=here/'generated37';dest.mkdir(exist_ok=True)
base=here/'measure37'
preview=len(sys.argv)>2
def read(f):
    with f.open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))
def load(name):return read(base/(name+'.csv'))
def ready(name):return not preview or (base/(name+'.csv')).exists()
def dump(name,x):
    if not x and preview:return
    with (dest/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(x[0]));w.writeheader();w.writerows(x)
    assert all(len(x[0])==len(t) and all(str(v) not in ('','None','nan','inf') for v in t.values()) for t in x)
def tex(name,x):
    if not x and preview:return
    assert len(set(map(len,x)))==1
    (dest/(name+'.tex')).write_bytes(''.join(' & '.join(map(str,t))+r'\\'+'\n' for t in x).encode())
def vec(x,k):return np.array([float(a[k]) for a in x])
def sub(t,**f):return [r for r in t if all(r[k]==v for k,v in f.items())]
def mean_sd(x,n=3):
    return '$'+f'{np.mean(x):.{n}f}'+r'\pm'+f'{np.std(x,ddof=1):.{n}f}'+'$'
def eff(t,n=1,err=True):
    return '$'+f"{t['difference']:+.{n}f}"+(r'\pm'+f"{t['paired_sd']:.{n}f}" if err else '')+(r'^{*}' if t['holm']<.05 else '')+'$'
models={'mini':'Qwen2.5-1.5B','old':'Qwen2-7B','q25':'Qwen2.5-7B','mis':'Mistral-7B','ll':'Llama 3-8B','q38':'Qwen3-8B','q14':'Qwen3-14B'}
target=['mini','q25','ll','q38','mis']
tasks=['q25','q38','mis']
lengths={'mini':28,'old':28,'q25':28,'mis':32,'ll':32,'q38':36,'q14':40}
tests=[]
def compare(family,panel,model,metric,left,right,a,b,scale=1):
    assert a.shape==b.shape and np.isfinite([a,b]).all()
    x=scale*(a-b)
    r=dict(family=family,panel=panel,model=model,metric=metric,left=left,right=right,n=len(x),left_mean=a.mean(),left_sd=a.std(ddof=1),right_mean=b.mean(),right_sd=b.std(ddof=1),multiplier=scale,difference=x.mean(),paired_sd=x.std(ddof=1),variance=x.var(ddof=1),positive=int((x>0).sum()),negative=int((x<0).sum()),_x=x)
    tests.append(r);return r
def adjust():
    for fam in sorted({x['family'] for x in tests if '_x' in x}):
        g=[x for x in tests if x['family']==fam]
        for n in sorted(set(x['n'] for x in g)):
            rows=[x for x in g if x['n']==n]
            t=np.stack([z.pop('_x') for z in rows],1)
            goal=np.abs(t.sum(0))-1.e-10
            if n==12:
                s=1.-2*((np.arange(4096)[:,None]>>np.arange(12))&1)
                vals=(np.abs(s@t)>=goal).mean(0)
            elif n==280:
                vals=[]
                for item in rows:
                    N=item['negative']+item['positive']
                    vals.append(min(1.,2*sum(math.comb(N,j) for j in range(1+min(item['negative'],item['positive'])))/2**N))
            else:
                rng=np.random.default_rng(37100+n);count=1
                for _ in range(25):
                    s=rng.integers(0,2,(4000,n),dtype=np.int8)*2-1
                    count=count+(np.abs(s@t)>=goal).sum(0)
                vals=count/100001
            for r,v in zip(rows,vals):r['p']=v
        p=0.
        for j,t in enumerate(sorted(g,key=lambda t:t['p'])):
            p=max(p,min(1.,t['p']*(len(g)-j)));t.update(family_n=len(g),holm=p)
def ordered(x,mode,n):
    t=sorted(sub(x,method=mode),key=lambda s:(int(s['item']),int(s['seg'])))
    assert len(t)==n
    assert [(int(v['item']),int(v['seg'])) for v in t]==([(j//2,j%2) for j in range(n)] if n==24 else [(j,0) for j in range(n)])
    return vec(t,'loss')
old=read(root/'generated30'/'paired30.csv')
nat=read(root/'generated30'/'native30.csv')
grid=['Gain','Plus','Full','Both','Inner','Outer']
fields=['full','clip','uniform','contract','inside','outside']
summary=[];sink=[];layout=[];cost=[];checked=[]
for tag,m in models.items():
    if not ready(tag+'_sink') or not ready(tag+'_native') or not ready(tag+'_jointpanel'): continue
    new=load(tag+'_sink')
    assert len(new)==24*12 and all(int(s['labels'])==1983 for s in new)
    rerun=load(tag+'_check') if ready(tag+'_check') else None
    prev=sub(old,model=m);bulk=sub(nat,model=m)
    assert [int(s['window']) for s in prev]==list(range(12))
    native=load(tag+'_native');same=load(tag+'_jointpanel')
    for raw,n in ((native,12),(same,24)):
        assert [(int(y['layer']),int(y['item'])) for y in raw]==[(i,j) for i in range(lengths[tag]) for j in range(n)]
    def agg(k,t=native,n=12):return vec(t,k).reshape(-1,n).mean(0).reshape(12,-1).mean(1)
    def metric(k):return agg(k,same,24)
    for key,field in [('Gain0_KL','kl_full'),('Plus0_KL','kl_clip')]:
        assert np.isclose(agg(key).mean(),vec(bulk,field).mean(),rtol=.02,atol=.02),(tag,key,agg(key),vec(bulk,field))
    top=vec(bulk,'top_first').mean()*100
    rec=dict(model=m,top=top)
    for count in (0,4,64):
        n=str(count)
        X={k:(vec(prev,f) if count==0 else ordered(new,n+'_'+k,24).reshape(12,2).mean(1)) for k,f in zip(grid,fields)}
        if count==0 and rerun:
            for k in ('Gain','Plus'):
                V=ordered(rerun,'0_'+k,24).reshape(12,2).mean(1)
                print(tag,k,'mean rerun change',round(1000*(V-X[k]).mean(),3))
                X[k]=V
        L,M=[{k:metric(k+n+'_'+kind) for k in ['Gain','Plus']} for kind in ('KL','MSE')]
        effect=compare('decoder','protect'+n,m,'NLL','Plus','Gain',X['Plus'],X['Gain'],1000)
        outer=compare('levels','protect'+n,m,'NLL','Outer','Inner',X['Outer'],X['Inner'],1000)
        compare('levels','protect'+n,m,'NLL','Both','Full',X['Both'],X['Full'],1000)
        attn=compare('attention','protect'+n,m,'KL','Plus','Gain',L['Plus'],L['Gain'])
        rec[n]=effect,outer,attn
        layout.append([m,n]+[mean_sd(X[k]) for k in grid])
        for j in range(12):
            sink.append(dict(model=m,window=j,preserved=count,**{k:x[j] for k,x in X.items()},**{k+'_mse':x[j] for k,x in M.items()},**{k+'_kl':x[j] for k,x in L.items()},**{k+'_independentKL':agg(k+n+'_KL')[j] for k in ['Gain','Plus']}))
        checked.append(dict(model=m,protected=count,top=top,mse_saving=100*(1-M['Plus'].mean()/M['Gain'].mean()),klGain=L['Gain'].mean(),klPlus=L['Plus'].mean(),indep_kl_diff=(agg('Plus'+n+'_KL')-agg('Gain'+n+'_KL')).mean(),NLL=effect['difference'],OuterInner=outer['difference']))
    summary.append(rec)
    g=lambda k:agg(k).mean()
    diff=compare('mass','Reference',m,'KL','Mass','Local',agg('Mass'),agg('Local'))
    db=compare('mass','Reference',m,'BlockKL','Mass','Local',agg('Mass_mass'),agg('Local_mass'))
    dw=compare('mass','Reference',m,'ConditionalKL','Mass','Local',agg('Mass')-agg('Mass_mass'),agg('Local')-agg('Local_mass'))
    cost.append((m,g('different')*100,g('Local'),db,dw,diff,g('bound')/g('abs_change'),100*g('cert')/g('accepted_pairs'),100*g('later')/g('accepted_pairs')))
adjust()
dump('prefix37',sink);dump('sensitivity37',checked)
tex('four37',layout)
tex('switch37',[[m,f'{change:.1f}',f'{local:.2f}',eff(db,2,False),eff(dw,2,False),eff(diff,2),f'{factor:.1f}',f'{cert:.2f}',f'{pos:.1f}'] for m,change,local,db,dw,diff,factor,cert,pos in cost])
tex('sinks37',[[s['model'],f"{s['top']:.1f}"]+[eff(s[n][2],1,False) for n in ('0','4','64')]+[eff(s[n][0]) for n in ('0','4','64')]+[eff(s['4'][1],1,False),eff(s['64'][1],1,False)] for s in summary])
for s in summary:
    print('sink',s['model'],*[round(s[n][0]['difference'],2) for n in ['0','4','64']])


# A separate, balanced set of five models. The same units underlie all rules in a row.
pairs=read(root/'generated32'/'pairs32.csv')
complete=[];losses={};lag=[];measures=[];primary=[];extension=[];extra=[]
for tag in target:
    m=models[tag]
    for panel,n in [('Original',12),('Stories',128),('Math',96),('Exam',96),('Long',24)]:
        mis=tag=='mis'
        loc=base if mis else root/'measure36'
        rep=2 if panel=='Original' else 1
        if mis and not ready('mis_'+panel+'_kl'):continue
        X=read(loc/(tag+'_'+panel+'_kl.csv'))
        size=lengths[tag]
        h={'mini':2,'q25':4}.get(tag,8)
        assert len(X)==size*n*rep*h
        assert all((int(r['layer']),int(r['item']),int(r['head']))==(j//(n*rep*h),j//h%(n*rep),j%h) for j,r in enumerate(X))
        def reduce(f):
            return vec(X,f).reshape(size,n,rep,h).mean((0,2,3))
        if panel=='Long':
            a=read(loc/(tag+'_tail.csv'))
            modes=['First','Min','Keys','Joint','D64']
            Y={s:vec(a,s) for s in modes}
            for u in [1,8,32,96]:
                first,second=[reduce(s+str(u)) for s in ('Min','Keys')]
                lag.append(compare('distance',str(u),m,'conditional KL','Min','Keys',first,second))
        else:
            if mis:
                if not ready('mis_'+panel+'_loss'):continue
                a=load('mis_'+panel+'_loss')
                def col(k):
                    b=ordered(a,k,n*rep) if panel!='Math' and panel!='Stories' else vec(sub(a,method=k),'loss')
                    assert len(b)==n*rep
                    return b.reshape(n,rep).mean(1)
            else:
                a=sub(pairs,model=m,panel=panel)
                def col(k):return vec(a,k)
            Y={name:col(k) for name,k in [('First','sinkK'),('Min','MSE'),('Keys','Odds'),('Joint','Joint'),('D64','D64')]}
        assert all(len(b)==n for b in Y.values())
        Z={s:reduce(s) for s in ['First','Min','Keys','D64']}
        for k,obs in [('KL',Z),('NLL',Y)]:
            for name,b in obs.items():
                measures.append(dict(model=m,panel=panel,metric=k,method=name,mean=b.mean(),sd=b.std(ddof=1),variance=b.var(ddof=1),n=n))
        kl=compare('all KL',panel,m,'KL','Min','Keys',Z['Min'],Z['Keys'])
        W={}
        for wr in ['Keys','Joint']:
            for b in ['First','Min','D64']:
                W[b,wr]=compare('NLL '+panel,panel,m,'NLL',b,wr,Y[b],Y[wr],1000)
        complete.append((panel,m,Y,Z,kl,W))
        losses[m,panel]=Y
        if mis:extension.append((panel,n,Y,Z,kl,W))
        if panel!='Exam' or (mis and not ready('mis_Exam_combo')):continue
        C=read(loc/(tag+'_Exam_combo.csv'))
        if not mis:C+=read(loc/(tag+'_Exam_stress.csv'))
        def aligned(k):
            b=sorted(sub(C,method=k),key=lambda x:int(x['item']))
            assert [x['source'] for x in b]==[x['source'] for x in (sub(a,method='Joint') if mis else a)]
            return vec(b,'loss')
        Z={s:aligned(s) for s in ['D32','D32fixed','D32mixed']}
        fx=[compare('values',panel,m,'NLL',l,r,Z[l],Z[r],1000) for l,r in [('D32','D32fixed'),('D32fixed','D32mixed')]]
        primary.append((m,Y,W,fx))
adjust()
dump('scores37',measures)
tex('exam37',[[m]+[f'{Y[k].mean():.4f}' for k in ['First','Min','Keys','Joint','D64']]+[eff(W['First','Joint'],2),eff(W['D64','Joint'],2,False)]+[eff(t,2,False) for t in fx] for m,Y,W,fx in primary])
tex('mistral37',[[panel,n]+[mean_sd(Y[k]) for k in ['First','Min','Keys','Joint','D64']]+[eff(W['First','Keys'],2),eff(W['First','Joint'],2)] for panel,n,Y,Z,kl,W in extension])
tex('miskl37',[[panel]+[mean_sd(Z[k],2) for k in ['First','Min','Keys','D64']]+[eff(kl,2)] for panel,n,Y,Z,kl,W in extension])
if lag:
    lines=[]
    for i,tag in enumerate(target):
        m=models[tag]
        data=sub(lag,model=m)
        if not data:continue
        lines.append(r'\distmodel{'+str(round(1.43+i*3.12,2))+'}{'+m+'}{'+','.join(f"{t['difference']:.6g}/{t['paired_sd']:.6g}" for t in data)+'}\n')
    (dest/'lines37.tex').write_bytes(''.join(lines).encode())

def pp(x):
    return f"{x['holm']:.4f}" if x['holm']>=.0001 else r'$<0.0001$'
panels=['Original','Stories','Math','Exam','Long']
complete.sort(key=lambda t:panels.index(t[0]))
tex('allloss37',[[pn,m]+[mean_sd(Y[k]) for k in ('First','Min','Keys','Joint','D64')]+[pp(W['First','Joint']),pp(W['Min','Keys']),pp(W['D64','Joint'])] for pn,m,Y,Z,kl,W in complete])
tex('attn37',[[pn,m]+[mean_sd(Z[k],2) for k in ('First','Min','Keys','D64')]+[eff(kl,2),pp(kl)] for pn,m,Y,Z,kl,W in complete])


acc=[];dense=[];accrows=[];denserows=[];tasksout=[];results=[]
for tag in tasks:
    m=models[tag]
    if ready(tag+'_accuracy'):
        d=load(tag+'_accuracy')
        modes=['ref','Axis','Axis4','Pivot4','Sparse','sinkK','MSE','Odds','Joint','D64']
        assert len(d)==len(modes)*280
        def sort(t):return sorted(sub(d,method=t),key=lambda a:int(a['item']))
        baseitems=sort('ref')
        assert len(set(x['item'] for x in baseitems))==280 and set(Counter(x['source'] for x in baseitems).values())=={20}
        A={}
        for t in modes:
            rows=sort(t)
            assert [(x['item'],x['answer']) for x in rows]==[(x['item'],x['answer']) for x in baseitems]
            A[t]=vec(rows,'match')
            acc.append(dict(model=m,writer=t,n=280,option=int(A[t].sum()),unrestricted=int(vec(rows,'exact').sum()),loss=vec(rows,'loss').mean(),different=int((vec(rows,'pick')!=vec(sort('sinkK'),'pick')).sum())))
        accrows.append([m]+[int(A[t].sum()) for t in modes])
        for wr in ('Odds','Joint'):
            for b in ('Axis','Axis4','Pivot4','Sparse','sinkK','MSE','D64'):
                compare('subjects','MMLU-Pro',m,'points',wr,b,A[wr],A[b],100)
    if ready(tag+'_causal'):
        d=load(tag+'_causal')
        d0=read(root/'measure36'/(tag+'_dense36.csv')) if tag!='mis' else []
        subset=list(range(12))+list(range(24,36))
        cells=['BF','First','Keys','Joint','D64']
        R={}
        for cell in cells:
            a=sub(d,mode=cell)
            assert [(int(t['doc']),int(t['bin'])) for t in a]==[(j,i) for j in subset for i in range(16)]
            def identities(items):return [(t['sha'],t['depth'],t['answer']) for t in items]
            assert identities(a)==identities(sub(d,mode='First'))
            R[cell]=vec(a,'correct').reshape(24,16).mean(1)
            dense.append(dict(model=m,writer=cell,correct=int(vec(a,'correct').sum()),n=384,prefixes=24,sd=100*R[cell].std(ddof=1),nll=vec(a,'nll').mean()))
            if d0 and cell!='BF':
                before=[x for x in d0 if x['mode']==cell and int(x['doc']) in subset]
                assert identities(before)==identities(a)
                tasksout.append(dict(model=m,writer=cell,original=int(vec(before,'correct').sum()),compressed=int(vec(a,'correct').sum()),changed=int((vec(a,'greedy')!=vec(before,'greedy')).sum())))
        family={}
        for wr in ('Keys','Joint'):
            for b in ('First','D64'):
                family[wr,b]=compare('causal','Ticket',m,'points',wr,b,R[wr],R[b],100)
        family['Keys','Joint']=compare('value retrieval','Ticket',m,'points','Keys','Joint',R['Keys'],R['Joint'],100)
        results.append((m,[int(round(R[t].mean()*384)) for t in cells],family))
adjust()
if accrows:tex('grade37',accrows);dump('acc37',acc)
if dense:
    dump('retrieval37',dense)
    tex('greedy37',[[m]+hits+[eff(t['Keys','First']),eff(t['Joint','First']),eff(t['Joint','D64'])] for m,hits,t in results])
    if tasksout:dump('matched37',tasksout)
if not preview:assert len(acc)==30 and len(dense)==15 and len(checked)==21 and len(primary)==5 and len(extension)==5


anchors=[];charges=[]
for tag in tasks:
    if not ready(tag+'_anchors') or not ready(tag+'_accuracy'):continue
    m=models[tag]
    d=load(tag+'_accuracy')+load(tag+'_anchors')
    def rows(k):return sorted(sub(d,method=k),key=lambda x:int(x['item']))
    types=['Axis','AxisBF','Axis4','Base','FixedBF','Pivot4','sinkK','sinkKV']
    X={}
    for k in types:
        x=rows(k)
        assert len(x)==280 and [(u['item'],u['answer']) for u in x]==[(u['item'],u['answer']) for u in rows('ref')]
        X[k]=vec(x,'match')
        anchors.append(dict(model=m,writer=k,option=int(X[k].sum()),unrestricted=int(vec(x,'exact').sum()),n=len(x),extra=k in ('AxisBF','FixedBF')))
    effects=[compare('anchors','MMLU-Pro',m,'points',a,b,X[a],X[b],100) for a,b in (('AxisBF','Axis'),('FixedBF','Base'),('Axis4','Axis'),('Pivot4','Base'),('sinkKV','sinkK'))]
    charges.append([m]+[int(X[t].sum()) for t in types])
adjust()
if anchors:dump('anchor37',anchors);tex('budget37',charges)
if not preview:assert len(anchors)==24 and len(list(base.glob('*.csv')))==48

# Unrestricted greedy paired transitions on matched prefixes
paired=[]
for tag in tasks:
    raw=load(tag+'_causal')
    for a,b in [('Keys','Joint'),('Keys','D64'),('Keys','First'),('Joint','D64')]:
        X,Y=[sub(raw,mode=f) for f in [a,b]]
        assert len(X)==len(Y)==384 and all((x['sha'],x['answer'],x['bin'])==(y['sha'],y['answer'],y['bin']) for x,y in zip(X,Y))
        u,v=[vec(rows,'correct') for rows in (X,Y)]
        paired.append(dict(model=models[tag],left=a,right=b,both_correct=int(u@v),left_only=int((u>v).sum()),right_only=int((u<v).sum()),both_incorrect=int((1-u)@(1-v)),net=int((u-v).sum()),different_outputs=sum(x['greedy']!=y['greedy'] for x,y in zip(X,Y))))
dump('transitions37',paired)

for m in models.values():
    if not sub(sink,model=m):continue
    def gap(n):
        items=sub(sink,model=m,preserved=n)
        return vec(items,'Plus')-vec(items,'Gain')
    for n1,n2 in [(0,4),(4,64)]:
        compare('prefix change','Original',m,'NLL','gap'+str(n1),'gap'+str(n2),gap(n1),gap(n2),1000)
for tag in target:
    m=models[tag]
    loc=base if tag=='mis' else root/'measure36'
    long=read(loc/(tag+'_Long_kl.csv'))
    def edge(u):
        diff=vec(long,'Min'+str(u))-vec(long,'Keys'+str(u))
        return diff.reshape(lengths[tag],24,-1).mean((0,2))
    compare('lag change','Long',m,'conditional KL','saving at 1','saving at 96',edge(1),edge(96))
adjust()

dump('tests37',tests)
