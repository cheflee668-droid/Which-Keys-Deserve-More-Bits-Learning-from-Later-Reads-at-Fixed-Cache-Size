"""Rebuild the direct-refit tables, figures and checks from archived observations. Python + NumPy."""
from choose21 import *
from pathlib import Path
import numpy as np,sys,math
D=Path(__file__).resolve().parent
R=Path(sys.argv[1]) if len(sys.argv)>1 else D/'results'
O=Path(sys.argv[2]) if len(sys.argv)>2 else D/'generated'
O.mkdir(exist_ok=True)
partial='--partial' in sys.argv
models={'mis':('Mistral-7B',32,8,4),'q25':('Qwen2.5-7B',28,4,7),'ll':('Llama 3-8B',32,8,4),'q14':('Qwen3-14B',40,8,5)}
titles={'fit16':'Fit','mse16':'MSE','end16':'Ends','rank':'Rank','gain':'Gain','one':'One','two':'Two','fit4':'W4','fitmix16':'Mix16','fitmix4':'Mix4','split':'Split','konly':'Keys','vonly':'Values','ref':'BF16','fit1':'W1','def16':'D16','def32':'D32','def64':'D64'}
titles.update(axes='Axis',acts='Action',kband='Early keys',krest='Other keys',vband='Late values',vrest='Other values')
T=defaultdict(list);S=defaultdict(list);P=[];C=[];test=[]
def tex(k,row):T[k].append(' & '.join(map(str,row))+r'\\')
def fmt(x):return f'{x:,.0f}'
def describe(x):return float(np.mean(x)),float(np.std(x,ddof=1))
def sd(x,n=2):
    a,b=describe(x)
    return ('$%+.*f'%(n,a)+r'\pm%.*f$'%(n,b)).replace('-0.00\\pm','0.00\\pm')
def contrast(fam,m,key,v,unit='mnat',signs=None):
    a,b=describe(v)
    z=np.asarray(v if signs is None else signs)
    w=int(sum(z>0));l=int(sum(z<0));n=w+l
    p=min(1.,sum(math.comb(n,j) for j in range(min(w,l)+1))*2.**(1-n))
    test.append(dict(family=fam,model=m,contrast=key,unit=unit,observations=len(v),mean=a,sd=b,positive=w,negative=l,sign_units=len(z),p=p))
def csvout(k,rows):
    if not rows:return
    with (O/(k+'.csv')).open('w',newline='') as ff:
        a=csv.DictWriter(ff,fieldnames=list(rows[0]));a.writeheader();a.writerows(rows)
def inputs(file):
    if partial and not (R/file).is_file():return []
    return read(R/file)
def local(tag):
    m,n,h,g=models[tag];per=n*h
    rows=inputs(tag+'_cal21.csv')
    if not rows:return
    assert len(rows)==per*36*5
    assert len({(t['layer'],t['head'],t['domain'],t['segment'],t['side'],t['axis']) for t in rows})==len(rows)
    assert Counter(t['domain'] for t in rows)=={a:b*per*5 for a,b in [('wiki',16),('story',8),('heldwiki',6),('heldgsm',6)]}
    plans=getplans(rows);base=plans['fit16'];err=plans['mse16']
    keys=sorted(base)
    assert len(keys)==2*per
    for a,z in plans.items():
        assert sorted(z)==keys
        if a in ('gain','rank'):
            assert all(z[k][0]==base[k][0] for k in keys)
            assert Counter((k[-1],v[0],v[1]=='9') for k,v in z.items())==Counter((k[-1],v[0],v[1]=='9') for k,v in base.items())
    cal=pool(rows,lambda x:train(x,'16'))
    plans['axes']={k:base[k][0]+str(min(range(10),key=lambda j:cal[k][base[k][0]]['m'+str(j)])) for k in keys}
    plans['acts']={k:err[k][0]+str(min(range(10),key=lambda j:cal[k][err[k][0]]['d'+str(j)])) for k in keys}
    for k in keys:
        S['maps'].append(dict(model=m,layer=k[0]+1,head=k[1]+1,side=k[2],**{a:z[k] for a,z in plans.items()}))
    def cost(A,k,name,score='d'):
        ax,j=plans[name][k]
        return A[k][ax][score+j]
    for k in keys:
        assert cost(cal,k,'fit16')<=min(cost(cal,k,z) for z in plans)+1.e-8
        assert cost(cal,k,'mse16','m')<=min(cost(cal,k,z,'m') for z in plans)+1.e-8
    U=[pool(rows,lambda x:x['domain']==dom and int(x['segment'])==j) for dom in ['heldwiki','heldgsm'] for j in range(6)]
    for side in 'kv':
        H=[k for k in keys if k[2]==side]
        def grid(name,f):
            return np.array([[cost(A,k,name,f) for k in H] for A in U])
        def aggregate(name,f='d'):return grid(name,f).sum(1)
        def delta(left,right='fit16',f='d'):
            return 100*(1-aggregate(right,f)/aggregate(left,f))
        def pooled(left,right='fit16',f='d'):return 100*(1-aggregate(right,f).sum()/aggregate(left,f).sum())
        a1=delta('mse16');a2=-delta('mse16',f='m')
        w=sum(base[k][0]!=err[k][0] for k in H)
        changes=sum(base[k]!=err[k] for k in H)
        middle=sum(base[k][1] not in '089' for k in H)
        diff=sum(base[k]!=plans['end16'][k] for k in H)
        side1=side.upper()
        print(tag,side,'higher tensor error and lower reader loss',sum((a1>0)&(a2>0)))
        tex('local21',[m,side1,per,changes,w,sd(a2),sd(a1),int(sum(a1>0))])
        tex('choices21',[m,side1]+[sum(base[k][0]==a for k in H) for a in 'ftr']+[sum(base[k][1]==a for k in H) for a in '089']+[middle,diff])
        contrast('local',m,side+' MSE to Fit',a1,'% reduction')
        values=[pooled('mse16',x) for x in ['axes','acts','fit16']]
        tex('axes21',[m,side1]+[f'{v:+.2f}' for v in values]+[(f'{pooled(a):+.3f}' if abs(pooled(a))>=.0005 else f'{pooled(a):+.5f}') for a in ['rank','gain','end16','fixed']])
        tex('stability21',[m,side1]+[sum(base[k]!=plans[a][k] for k in H) for a in ['fit1','fit4','fitmix4','fitmix16']]+[sd(delta(a)) for a in ['fit1','fit4','fitmix4','fitmix16']])
        print(tag,side,'changed/axis/interior',changes,w,middle,'local',sd(a2),sd(a1),'vs Ends',sd(delta('end16'),3),'vs Split',sd(delta('split'),2),'KIVI',sd(delta('one')),sd(delta('two')))
        for i,k in enumerate(H):
            v=[sum(cost(t,k,a,f) for t in U) for f in 'md' for a in ('mse16','fit16')]
            S['heads'].append(dict(model=m,side=side,layer=k[0]+1,head=k[1]+1,MSE=err[k],Fit=base[k],mse_before=v[0],mse_after=v[1],loss_before=v[2],loss_after=v[3]))
        for name in plans:
            for j,(u,v) in enumerate(zip(aggregate(name,'m'),aggregate(name,'d'))):
                S['local'].append(dict(model=m,tensor=side,method=name,window=j,nmse=u,loss=v))
        C.append((tag,side,*values,middle,per,sd(a1),sd(a2)))
    parts=inputs(tag+'_parts21.csv')
    if not parts:return
    assert len(parts)==12*per
    B={k:sum(float(x[k]) for x in parts) for k in list(parts[0])[4:]}
    N=B['seen']
    assert N==12*per*62*g
    for x in parts:
        i=(0 if x['domain']=='heldwiki' else 6)+int(x['segment'])
        for a in ['mse16','fit16','end16']:
            L=lambda f: float(x[a+'_'+f])
            assert abs(L('kl')-L('across')-L('within'))<1.e-7
            for s,label in [('v','error'),('k','kl')]:
                v=cost(U[i],(int(x['layer']),int(x['head']),s),a)
                assert abs(L(label)-v)<.003+1.e-4*max(v,1.),(m,a,s,L(label),v)
    fmtp=lambda x:f'{1000*x/N:.2f}'
    m0,f0=[B[a+'_kl'] for a in ('mse16','fit16')]
    u,v=[B['mse16_'+k]-B['fit16_'+k] for k in ('across','within')]
    assert abs(m0-f0-u-v)<1.e-6
    tex('blocks21',[m,fmt(N),fmt(B['strict']),f"{B['strict']*100/N:.1f}"]+[fmtp(B[v]) for v in ['floor','time_two']]+[fmtp(B[a+'_'+k]) for k in ['across','within'] for a in ['mse16','fit16']])
    tex('blockmain21',[m,fmt(N),fmt(B['strict']),f"{B['strict']*100/N:.1f}"]+[f'{1000*x/N:+.2f}' for x in (u,v,u+v)])
    print(tag,'floor',B['strict'],N,'component',fmtp(u),fmtp(v),fmtp(u+v))
    byhead=defaultdict(Counter)
    for row in parts:
        h=(int(row['layer']),int(row['head']),'k')
        byhead[h].update({k:float(row[k]) for k in ['floor','time_two','strict','seen','margin']})
    L=[]
    for h,bh in byhead.items():
        select=min(range(10),key=lambda j:cal[h]['t']['d'+str(j)])
        fixed=min(sum(d[h]['t']['d'+str(j)] for d in U) for j in range(9))
        assert bh['floor']<=fixed+0.002
        assert bh['seen']==62*12*g
        strict=bh['time_two']+1.e-8*bh['seen']<bh['floor']
        beats=bh['time_two']+1.e-8*bh['seen']<fixed
        decision=base[h]
        row=dict(model=m,layer=h[0]+1,head=h[1]+1,share=bh['strict']/bh['seen'],certified=int(strict),beats=int(beats),temporal_action=select,chosen=decision,loss_split=bh['time_two'],floor=bh['floor'],best_fixed=fixed,readers=bh['seen'])
        S['witness'].append(row);L.append(row)
    group=[sum(z['certified'] for z in L),sum(z['beats'] for z in L),sum(z['temporal_action']==9 for z in L),sum(z['chosen']=='t9' for z in L)]
    print(tag,'certified/beat/select time/select all',group)
    C0=[z for z in L if z['certified']]
    C1=[z for z in L if not z['certified']]
    print('cert_sel',sum(z['temporal_action']==9 for z in C0),'actual',sum(z['chosen']=='t9' for z in C0),'frac_uncert',sum(z['beats'] for z in C1))
    tex('witness21',[m,per]+group+[sum(z['temporal_action']==9 for z in C0),sum(z['chosen']=='t9' for z in C0)])
    e0,e1=[B[a+'_error'] for a in ('mse16','fit16')]
    d0,d1=[B[a+'_diag'] for a in ('mse16','fit16')]
    print('Value diagnostic',[(k,round(100*u/e0,3)) for k,u in zip(['diagonal','cross','total'],(d0-d1,e0-e1-d0+d1,e0-e1))])
    tex('value21',[m]+[f'{x/N:.5g}' for x in (d0,e0-d0,e0,d1,e1-d1,e1)]+[f'{100*x/e0:+.3f}' for x in (d0-d1,e0-e1-d0+d1,e0-e1)])
    S['blocks'].append(dict(model=m,**B))
    P.append((tag,1000*u/N,1000*v/N,100*B['strict']/N))

def bymethod(rows):
    out=defaultdict(list)
    for row in rows:out[row['method']].append(row)
    return out
def seq(rows):
    assert len(rows)==24
    t={(int(x['item']),int(x['seg'])):float(x['loss']) for x in rows}
    assert all(int(x['labels'])==1983 and int(x['length'])==2048 and x['source']==('test' if int(x['item'])<6 else 'worked') for x in rows)
    return np.array([.5*(t[j,0]+t[j,1]) for j in range(12)])
def accounting(tag):
    m,n,h,g=models[tag];H=n*h
    rows=inputs(tag+'_def18.csv')
    if not rows:return
    assert len(rows)==H*64*3
    size=[]
    for target,group in [(4.,16),(5.,32),(5.5,64)]:
        y=[x for x in rows if float(x['target'])==target]
        assert len(y)==len(set((x['layer'],x['pair']) for x in y))==H*64
        b=[int(x['bit']) for x in y]
        assert set(b)<={1,2,4,8} and sum(b)==len(y)*target
        assert sum(b)+H*128*(2+16/group)==H*128*5
        size.append(4*sum(2**x for x in b)/2**20)
    tex('storage21',[m,H]+[f'{y:.2f}' for y in [H*128*1984*5/8/2**20,H*128*64*4/2**20]]+[2*H]+[f'{z:.2f}' for z in size])

def short(tag):
    m=models[tag][0]
    x=bymethod(inputs(tag+'_base21_text.csv'))
    x.update(bymethod(inputs(tag+'_def21_18_kv8_text.csv')))
    x.update(bymethod(inputs(tag+'_cross21_text.csv')))
    x.update(bymethod(inputs(tag+'_layers21_text.csv')))
    keys='ref one two split fit16 end16 mse16 konly vonly rank gain fit1 fit4 fitmix4 fitmix16 axes acts kband krest vband vrest'.split()+'def16 def32 def64'.split()
    if not partial:assert set(x)==set(keys),(m,list(x))
    L={a:seq(rows) for a,rows in x.items() if len(rows)==24}
    if not L:return
    print(tag,'short',[(a,round(y.mean(),5)) for a,y in L.items()])
    if not partial:assert len(L)==len(keys)
    val=lambda a:f'{L[a].mean():.5f}' if a in L else '--'
    delta=lambda a,b='fit16':1000*(L[a]-L[b])
    diff=lambda a,b='fit16':sd(delta(a,b)) if a in L and b in L else '--'
    for a in keys:
        if a in L:
            y=L[a]
            for j,v in enumerate(y):S['short'].append(dict(model=m,method=titles[a],window=j,source='WikiText' if j<6 else 'GSM8K',nll=v))
    if 'fit16' not in L:return
    for a in ['mse16','end16','one','two','split','rank','gain','def16','def32','def64']:
        if a not in L:continue
        fam='primary' if a in ('mse16','end16') else ('books' if a.startswith('def') else 'controls')
        contrast(fam,m,titles[a]+' to Fit',delta(a))
    methods='one two split mse16 end16 fit16 def16 def32 def64'.split()
    minimum=min((val(a) for a in methods if a in L),default=None)
    tex('base21',[m,val('ref')]+[r'\textbf{'+val(a)+'}' if val(a)==minimum else val(a) for a in methods])
    tex('shifts21',[m]+[diff(a) for a in ('mse16','end16','rank','gain')]+[int(sum(delta('mse16')>0))])
    if 'acts' in L:
        tex('cross21',[m,val('axes'),val('acts')]+[sd(delta('mse16',b)) for b in ['axes','acts','fit16']]+[sd(delta('mse16')-delta('mse16','axes')-delta('mse16','acts'))])
        for b in ['axes','acts']:contrast('cross',m,'MSE to '+titles[b],delta('mse16',b))
    for side in 'kv':
        z=[a for a in S['heads'] if a['model']==m and a['side']==side]
        Ls=models[tag][1]
        effect=np.array([sum(a['loss_before']-a['loss_after'] for a in z if a['layer']==i+1) for i in range(Ls)])
        parts=100*effect/effect.sum()
        for i,v in enumerate(parts):S['depth'].append(dict(model=m,side=side,layer=i+1,loss_reduction=effect[i],percentage=v))
        quarters=[x.sum() for x in np.split(parts,4)]
        coords=' '.join('(%d,%.6f)'%(i+1,a) for i,a in enumerate(parts))
        T['profile21'].append(r'\expandafter\def\csname mass'+tag+side+r'\endcsname{'+coords+'}')
        if side+'rest' in L:
            ab=[side+k for k in ['band','rest','only']]
            tex('bands21',[m,side.upper()]+[f'{a:.1f}' for a in quarters]+[sd(delta('mse16',a)) for a in ab])
            for a in ab[:2]:contrast('exploratory',m,'MSE to '+titles[a],delta('mse16',a))
    if all(a in L for a in ('konly','vonly','mse16')):
        for b in ['konly','vonly']:
            contrast('tensor',m,'MSE to '+titles[b],delta('mse16',b))
        for j,source in enumerate(('WikiText','GSM8K')):
            u=slice(6*j,6*j+6)
            tex('sources21',[m,source]+[sd(delta('mse16',b)[u]) for b in ['konly','vonly','fit16']]+[sd(delta('end16')[u])])
        tex('interaction21',[m,sd(delta('mse16','konly')),sd(delta('mse16','vonly')),sd(delta('mse16')),sd(delta('mse16')-delta('mse16','konly')-delta('mse16','vonly'))])
        def pts(a):
            return ' '.join('(%.3f,%.6f)'%(j+1,v) for j,v in enumerate(delta('mse16',a)))
        for a in ['konly','vonly','fit16']:
            T['pts21'].append(r'\expandafter\def\csname '+tag+a+r'\endcsname{'+pts(a)+'}')
    tex('calibrate21',[m,val('fit16')]+[diff(a) for a in ('fit1','fit4','fitmix4','fitmix16')])
    tex('calabs21',[m]+[val(a) for a in ('fit1','fit4','fitmix4','fit16','fitmix16','rank','gain','konly','vonly')])
    if 'fit16' in L:
        tex('defect21',[m]+[val(a) for a in ('def16','def32','def64','fit4','fit16')]+[diff('def64',a) for a in ('fit4','fit16')])
    for a in ('fit1','fit4','fitmix4','fitmix16'):
        if a in L:contrast('calibration',m,titles[a]+' to Fit',delta(a))
def streams(tag):
    m=models[tag][0]
    x=bymethod(inputs(tag+'_games21_stream.csv'))
    keys='ref mse16 end16 fit16 fit4 fitmix16'.split()
    x.update(bymethod(inputs(tag+'_tensor21_stream.csv')))
    if not partial:assert set(x)==set(keys+['konly','vonly'])
    if 'fit16' not in x:return
    L={};A={};Q={};IDS={};N=16
    for name,a in x.items():
        assert len(a)==3*N
        assert all(int(r['labels'])==[1984,2048,2048][int(r['seg'])] for r in a)
        for r in a:
            assert IDS.setdefault((int(r['item']),int(r['seg'])),r['ids'])==r['ids']
            assert 0<=int(r['match'])<=int(r['questions'])==len(r['ids'].split('|'))
        d={(int(r['item']),int(r['seg'])):float(r['loss']) for r in a}
        T0=np.array([[d[j,i] for i in range(3)] for j in range(N)])
        L[name]=T0@np.array([1984,2048,2048])/6080
        A[name]=sum(int(r['match']) for r in a)
        Q[name]=T0
        for j,v in enumerate(L[name]):S['stream'].append(dict(model=m,stream=j,method=titles[name],nll=v,first=T0[j,0],middle=T0[j,1],last=T0[j,2]))
    u=[int(z) for v in IDS.values() for z in v.split('|')]
    held={int(z['item']) for z in read(R/'pro10_sample.csv')}
    assert len(u)==len(set(u)) and not set(u)&held
    print(tag,'stream',len(u),[(a,round(v.mean(),5),A[a]) for a,v in L.items()])
    if not set(keys)<=set(x):return
    if 'vonly' in L:
        move=lambda b:1000*(L['mse16']-L[b])
        tex('longside21',[m]+[f'{L[a].mean():.5f}' for a in ['konly','vonly']]+[sd(move(a)) for a in ['konly','vonly','fit16']]+[sd(move('fit16')-move('konly')-move('vonly'))])
        for b in ['konly','vonly']:contrast('transfer',m,'MSE to '+titles[b],move(b))
    delta=lambda a:1000*(L[a]-L['fit16'])
    for a in keys[1:]:
        if a!='fit16':contrast('stream',m,titles[a]+' to Fit',delta(a))
    tex('stream21',[m]+[f'{L[a].mean():.5f}' for a in keys[:4]]+[sd(delta(a)) for a in ['mse16','end16']]+[int(sum(delta('mse16')>0))])
    tex('late21',[m]+[f'{L[a].mean():.5f}' for a in keys[3:]]+[sd(delta(a)) for a in keys[4:]])
    for j in range(3):
        tex('thirds21',[m,fmt(2048*(j+1))]+[f'{Q[a][:,j].mean():.5f}' for a in keys[:4]]+[sd(1000*(Q[a][:,j]-Q['fit16'][:,j])) for a in keys[1:3]])
def tasks(tag):
    m=models[tag][0]
    x=bymethod(inputs(tag+'_answers21_pro10.csv'))
    if not partial:assert set(x)=={'fit16','end16','mse16'}
    sample={z['item']:z['subject'] for z in read(R/'pro10_sample.csv')}
    A={};ids={}
    for name,data in x.items():
        assert len(data)==len(sample)==1120
        assert set(z['item'] for z in data)==set(sample)
        pred={}
        for z in data:
            i=z['item']
            assert ids.setdefault(i,(z['answer'],z['length']))==(z['answer'],z['length'])
            assert sample[i]==z['source']
            a=np.array([float(z[t]) for t in 'ABCDEFGHIJ'])
            assert np.argmax(a)==int(z['pick']) and int(z['match'])==int(int(z['pick'])==int(z['answer']))
            assert abs(math.log(np.exp(a).sum())-a[int(z['answer'])]-float(z['loss']))<1.e-6
            pred[i]=int(z['match'])
        A[name]=np.array([pred[z] for z in sorted(sample,key=lambda k:(sample[k],k))])
    if not partial or len(A)==3:
        print(tag,'pro10',[(a,v.sum()) for a,v in A.items()])
        out=[m]+[int(A[a].sum()) for a in ('mse16','end16','fit16')]
        for name in ['mse16','end16']:
            z=A['fit16']-A[name];v=z.reshape(14,80).mean(1)*100
            contrast('questions',m,titles[name]+' to Fit',v,'pp',z)
            out.extend([int((z>0).sum()),int((z<0).sum()),sd(v)])
        tex('tasks21',out)
def times(tag):
    m,n,h,g=models[tag]
    x=inputs(tag+'_packed21.csv')
    if not x:return
    if partial and len(x)!=2*(n//4)*5*4:return
    assert len(x)==2*(n//4)*5*4
    for t in (2048,8192):
        by=bymethod([r for r in x if int(r['n'])==t])
        y={}
        for name in ['one','two','end16','fit16']:
            z=by[name]
            assert all(int(r['packed'])==2*h*128*(t-64)*5//16 and int(r['tail'])==h*128*64*4 for r in z)
            assert all(abs(float(r['amortized_us'])-float(r['read_us'])-float(r['write_us'])/64)<1.e-8 for r in z)
            def av(field):return np.array([np.mean([float(r[field]) for r in z if int(r['layer'])==i]) for i in range(0,n,4)])
            y[name]=av('amortized_us')
            for j,v in enumerate(y[name]):
                S['latency'].append(dict(model=m,context=t,layer=4*j+1,policy=titles[name],write_us=av('write_us')[j],read_us=av('read_us')[j],amortized_us=v))
            def fmt0(a):return '$%.1f\\pm%.1f$'%describe(a)
            tex('latency21',[m,fmt(t),titles[name],f"{av('buckets').mean():.2f}"]+[fmt0(av(f)) for f in ('write_us','read_us','amortized_us')])
        rel=lambda a:100*(y['fit16']/y[a]-1)
        tex('cost21',[m,fmt(t)]+[f'{z.mean():.1f}' for z in y.values()]+[sd(rel(a),1) for a in ['two','end16']])
        print(tag,t,'time',sd(rel('two'),1),sd(rel('end16'),1))

def extra(tag):
    if tag not in ('q25','mis'):return
    m=models[tag][0]
    q=inputs(tag+'_games21_stream.csv')
    ext=inputs(tag+'_rest21_stream.csv')
    if not ext:return
    orig=bymethod(q);rest=bymethod(ext)
    names=['mse16','end16','fit16','fitmix16']
    if partial and (not set(names)<=set(orig) or set(rest)!=set(names)):return
    assert set(rest)==set(names)
    U={};tl={};D={};A={}
    for a in names:
        rows=orig[a]+rest[a]
        assert len(rows)==192
        for u in rows:
            i=int(u['item']);j=int(u['seg'])
            assert U.setdefault((i,j),u['ids'])==u['ids']
            assert int(u['labels'])==[1984,2048,2048][j]
            assert len(u['ids'].split('|'))==int(u['questions'])>=int(u['match'])>=0
        t={(int(r['item']),int(r['seg'])):float(r['loss']) for r in rows}
        assert len(t)==192
        b=np.array([[t[j,i] for i in range(3)] for j in range(64)])
        D[a]=b@np.array([1984,2048,2048])/6080
        tl[a]=b
        A[a]=sum(int(r['match']) for r in rows)
        for j in range(16,64):
            S['stream'].append(dict(model=m,stream=j,method=titles[a],nll=D[a][j],first=b[j,0],middle=b[j,1],last=b[j,2]))
    ids=[int(k) for s in U.values() for k in s.split('|')]
    assert len(ids)==len(set(ids))==(1788 if tag=='mis' else 1960)
    assert not set(ids)&{int(r['item']) for r in read(R/'pro10_sample.csv')}
    delta=lambda a:1000*(D[a]-D['fit16'])
    tex('ext21',[m]+[f'{D[a].mean():.5f}' for a in names]+[sd(delta(a)) for a in ('mse16','end16','fitmix16')]+[int(sum(delta('mse16')>0))])
    tex('exthits21',[m,fmt(len(ids))]+[A[a] for a in names]+[sd(1000*(tl['mse16'][:,j]-tl['fit16'][:,j])) for j in range(3)])
    print(tag,'64 streams',[(a,round(D[a].mean(),5),A[a],sd(delta(a))) for a in names])
    for a in ('mse16','end16','fitmix16'):contrast('expanded',m,titles[a]+' to Fit',delta(a))

def finish():
    for fam in set(r['family'] for r in test):
        z=sorted([r for r in test if r['family']==fam],key=lambda u:u['p'])
        p=0.
        for i,r in enumerate(z):
            p=max(p,min(1,r['p']*(len(z)-i)));r['holm']=p
    if not partial:
        assert Counter(r['family'] for r in test)=={'primary':8,'local':8,'questions':8,'books':12,'tensor':8,'controls':20,'stream':16,'calibration':16,'expanded':6,'transfer':8,'cross':8,'exploratory':16}
    for r in test:
        if r['family'] in ('primary','tensor','stream','questions','expanded') and (r['family']!='stream' or r['contrast'].split()[0] in ('MSE','Ends')):
            tex('tests21',[r['model'],r['family'].capitalize(),r['contrast'],r['positive'],r['negative'],sd0(r['p']),sd0(r['holm'])])
    for i in 'kv':
        for a in range(3):
            T['effects21'].append(r'\expandafter\def\csname eff'+i+str(a)+r'\endcsname{'+' '.join('(%.1f,%.6f)'%(j+1,x[a+2]) for j,x in enumerate(v for v in C if v[1]==i))+'}')
    for k,t in T.items():(O/(k+'.tex')).write_text('\n'.join(t)+'\n',encoding='utf8')
    for k,t in S.items():csvout(k,t)
    csvout('tests',test)
    if P:print('probe',sum(x['seen'] for x in S['blocks']),sum(x['strict'] for x in S['blocks']))
def sd0(v):return ('%.4f'%v) if v>=1.e-4 else r'$<0.0001$'
if __name__=='__main__':
    for tag in models:
        local(tag);accounting(tag);short(tag);streams(tag);tasks(tag);times(tag);extra(tag)
    finish()

