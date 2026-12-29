"""Paired evaluation of packed adaptive writes. From the archive root run verify.py."""
from pathlib import Path
import sys,csv,math,numpy as np
base=Path(__file__).resolve().parent
if len(sys.argv)==1:
    raw,out=base/'measure29',base/'generated29'
else:
    base,raw,out=map(Path,sys.argv[1:4])
out.mkdir(exist_ok=True)
def rows(path):
    with path.open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def put(file,x):
    with (out/(file+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(x[0]));w.writeheader();w.writerows(x)
def table(name,x):
    assert len(set(map(len,x)))==1 and all(str(k).strip() not in ('','--','None','nan') for l in x for k in l)
    (out/(name+'.tex')).write_text(''.join(' & '.join(map(str,l))+r'\\'+'\n' for l in x),encoding='utf8')
def group(a,c):return [x for x in a if x['method']==c]
def col(a,k):return np.array([float(t[k]) for t in a])
def sel(a,k,order='window',key='nll'):
    z=sorted(group(a,k),key=lambda r:int(r[order]))
    assert [int(r[order]) for r in z]==list(range(len(z))) and len(z)
    return col(z,key)
def get(f):return rows(raw/(f+'.csv'))
def d(a,p=5):return f'{np.mean(a):.{p}f}'
def sd(a,p=2):return '$'+f'{np.mean(a):+.{p}f}'+r'\pm'+d(np.std(a,ddof=1),p)+'$'
def tests(delta):
    w=int(sum(delta>0));l=int(sum(delta<0));n=w+l
    p=min(1.,2*sum(math.comb(n,i) for i in range(min(w,l)+1))/(1<<n))
    return dict(saving=np.mean(delta),sd=np.std(delta,ddof=1),wins=w,losses=l,p_sign=p)
def holm(x):
    p=0.
    for j,z in enumerate(sorted(x,key=lambda r:r['p_sign'])):
        p=max(p,min(1.,z['p_sign']*(len(x)-j)));z['holm']=p
def avg(a):
    t=sorted(a,key=lambda x:(int(x['item']),int(x['seg'])))
    assert [(int(x['item']),int(x['seg'])) for x in t]==[(i,j) for i in range(12) for j in range(2)]
    assert {int(x['labels']) for x in t}=={1983}
    return col(t,'loss').reshape(12,2).mean(1)
def fromfiles(*files):
    return sum([rows(base/f) for f in files],[])
labels={'pre':'Pre','all':'Fixed','req':'Request-64','def64':'D64','risk':'Assign','mse':'Rank','end':'End','gain':'Gain','joint':'Read','free':'Assign','edfree':'End','jfree':'Read','best':'Gain','direct':'Exposure','endpoint':'Endpoint'}
def nice(k):return labels[k.split('_')[0]]
names={'mini':'Qwen2.5-1.5B','old':'Qwen2-7B','q25':'Qwen2.5-7B','mis':'Mistral-7B'}
X=fromfiles('generated28/continuation28.csv')
abi=fromfiles('generated25/loss25.csv','generated27/decoder_updates27.csv')
d64=fromfiles('generated24/short24.csv')
allshort=[];paired=[];main=[];quot=[];nq=[];rates=[];extra=[]
stats={};broad={}
control=['risk_32','end_32','mse_32','gain_32','joint_32']
free=['free_0','edfree_0','best_0','jfree_0']
for tag,name in names.items():
    xs=get(tag+'_adaptive2921_text')+get(tag+'_grid2921_text')
    v={k:avg(group(xs,k)) for k in sorted({x['method'] for x in xs})}
    v['req']=avg(fromfiles('measure28/'+tag+'_request2821_text.csv'))
    v['all']=np.array([float(t['nll']) for t in sorted([x for x in abi if x['model']==name and x['write']==('preC' if tag=='mis' else 'preB')],key=lambda x:int(x['window']))])
    v['pre']=np.array([float(t['nll']) for t in sorted([x for x in abi if x['model']==name and x['write']=='pre'],key=lambda x:int(x['window']))])
    if tag in ('q25','mis'):
        v['def64']=sel([x for x in d64 if x['model']==name],'D64')
    else:
        v['def64']=avg(get(tag+'_base2921_text'))
        bits=[x for x in get(tag+'_def18') if float(x['target'])==5.5]
        assert len(bits)==28*(128 if tag=='mini' else 256) and np.mean(col(bits,'bit'))==5.5
        rates.append(dict(model=name,pairs=len(bits),bits_per_pair=5.5,center_bytes=int(4*np.exp2(col(bits,'bit')).sum())))
    assert all(len(t)==12 and np.isfinite(t).all() for t in v.values()),(name,{k:len(t) for k,t in v.items()})
    stats[tag]=v
    for k,a in v.items():
        allshort+=[dict(model=name,window=j,method=k,nll=a[j]) for j in range(12)]
    for n in (3,8,32):
        score=[f'{k}_{n}' for k in ('mse','end','gain','risk','joint')]
        quot.append([name,n,*[d(v[k]) for k in score],sd((v[score[0]]-v[score[-1]])*1000)])
        for s in score[-2:]:
            for t in score+['req','all','def64']:
                if t==s:continue
                paired.append(dict(model=name,k=n,policy=s,reference=t,**tests(1000*(v[t]-v[s]))))
    for s in ('free_0','jfree_0'):
        for t in free+['req','all','def64']:
            if s==t:continue
            paired.append(dict(model=name,k=0,policy=s,reference=t,**tests(1000*(v[t]-v[s]))))
    main.append([name,*[d(v[k]) for k in ('pre','all','req','def64','mse_32','end_32','gain_32','risk_32','joint_32')]])
    nq.append([name,*[d(v[k]) for k in ['all','req','def64']+free],sd(1000*(v['best_0']-v['jfree_0']))])
    print(tag,'short',main[-1],nq[-1])
    if tag in ('q25','mini'):
        extra.append([name,*[d(v[k+'_'+str(n)]) for n in (3,32) for k in ('endpoint','direct','end','risk')]])
    a=get(tag+'_scope29')
    native={};z=[]
    for k in sorted({x['method'] for x in a}):
        h=sorted(group(a,k),key=lambda x:(int(x['layer']),int(x['window'])))
        layers=32 if tag=='mis' else 28
        assert len(h)==layers*12 and len({(r['layer'],r['window']) for r in h})==len(h)
        p={f:col(h,f).reshape(layers,12).mean(0) for f in ('rate','kl','mse','assignment','overlap')}
        if '_' in k and int(k.split('_')[1])>0:assert np.allclose(p['rate'],int(k.split('_')[1])/256)
        native[k]=p
        z.append(dict(model=name,method=k,**{key:float(val.mean()) for key,val in p.items()}))
    broad[tag]=native
    if tag=='q25':
        for k in ['pre','all']+control+free:
            m=native[k]
            s=nice(k)+(' (open)' if k in free else '')
            print('native',s,*[d(m[t],6) for t in ('rate','assignment','mse','kl')])
    if tag=='mini':local=[]
    local+=z
for h in (0,3,8,32):
    z=[t for t in paired if t['k']==h]
    holm(z)
put('short29',allshort);put('pairs29',paired);put('static29',rates);put('scope_summary29',local)
table('decoder29',main);table('quota29',quot);table('open29',nq);table('exposure29',extra)
localout=[]
for tag,name in names.items():
    for n in (3,8,32):
        z=broad[tag];cols=[]
        for k in ('mse','risk','joint'):
            u=z[k+'_'+str(n)]
            cols.extend([d(u['assignment']*1000,3),d(u['mse'],5),d(u['kl'],2)])
        localout.append([name,n,*cols])
table('native29',localout)
# Plot coordinates are generated from the same per-window records as the tables.
plot=[]
for f,(low,span) in enumerate(((0.,9.),(60.,60.),(1.5,.40))):
    plot.append(r'\begin{scope}[xshift='+str(f*5.70)+'cm]')
    for k,c,shape,dash in [('mse','ink','square*','dashed'),('joint','jade','triangle*','densely dotted'),('risk','rust','*','solid')]:
        pts=[]
        for j,quota in enumerate((3,8,32)):
            key=k+'_'+str(quota);vals=broad['q25'][key]
            value=[1000*vals['assignment'].mean(),vals['kl'].mean(),stats['q25'][key].mean()][f]
            x=[1.04,2.86,4.68][j]
            y=(value-low)*2.24/span
            assert 0<=y<=2.24
            pts.append(f'({x:.2f},{y:.5f})')
        plot.append(r'\draw['+c+','+dash+r',line width=1.05pt] plot[mark='+shape+r',mark options={solid,draw=white,fill='+c+r',line width=.35pt},mark size=2.35pt] coordinates {'+' '.join(pts)+'};')
    plot.append(r'\end{scope}')
(out/'plot29.tex').write_text('\n'.join(plot)+'\n',encoding='utf8')

wins=[]
for k in ['end','risk','joint']:
    sums={key:0 for key in ['assignment','mse','kl','nll']}
    for tag in names:
        for n in (3,8,32):
            key=k+'_'+str(n);refkey='mse_'+str(n)
            for loss in ('assignment','mse','kl'):
                sums[loss]+=int(broad[tag][key][loss].mean()<broad[tag][refkey][loss].mean())
            sums['nll']+=int(stats[tag][key].mean()<stats[tag][refkey].mean())
    wins.append(dict(policy=k,**sums))
put('metric_wins29',wins)

# Deployed-radius extension.
W=['fixed_0','shrink_0','fit_0','sorted_32','shrink_32','fit_32']
width_rows=[];width_pairs=[];expanded=[]
names_w=['Radius','Read+ open','Gain+ open','Rank+','Read+','Gain+']
for tag,name in names.items():
    v=stats[tag]
    x=get(tag+'_fix2921_text')
    for k in W:
        v[k]=avg(group(x,k))
        expanded.extend(dict(model=name,method=k,window=j,nll=t) for j,t in enumerate(v[k]))
    width_rows.append([name,*[d(v[k]) for k in W],sd((v['best_0']-v['fit_0'])*1000)])
    for s in ('shrink_0','shrink_32','fixed_0','fit_0'):
        for t in ['def64','req','all','pre','jfree_0','free_0','best_0','mse_32','end_32','gain_32','risk_32','joint_32']+W:
            if s!=t:width_pairs.append(dict(model=name,policy=s,reference=t,**tests(1000*(v[t]-v[s]))))
    print(tag,'radius',width_rows[-1])
holm(width_pairs)
put('width29',expanded);put('width_pairs29',width_pairs);table('width29',width_rows)
# Paired prefix evaluation
prefix={}
for row in X:
    if row['model']!=names['q25']:continue
    for key,alias in [('bf','ref'),('pro','req'),('preB','all'),('pre','pre')]:
        prefix.setdefault(alias,[]).append(float(row[key]))
for k in prefix:prefix[k]=np.array(prefix[k])
for f in sorted(raw.glob('q25_prefix29_*.csv')):
    if f.name.endswith('_rep.csv'):continue
    full=rows(f)
    for k in sorted({t['method'] for t in full}):
        assert k not in prefix and {int(t['labels']) for t in group(full,k)}=={2047}
        prefix[k]=sel(full,k)
        assert len(prefix[k])==12
assert set(control+W+['def64','best_0','free_0','jfree_0'])<=set(prefix)
put('prefix29',[dict(method=k,window=i,nll=t) for k,y in prefix.items() for i,t in enumerate(y)])
print('prefix',[(k,d(t)) for k,t in prefix.items()])
ref=stats['q25']
cross=[]
pairsx=[]
methods=['pre','all','req','def64','mse_32','end_32','gain_32','risk_32','joint_32','free_0','best_0','jfree_0']+W
for k,s in zip(methods,['Pre','Pre-bias','Request','D64','Rank','End','Gain','Assign','Read','Assign open','Gain open','Read open']+names_w):
    left=1000*(ref['def64']-ref[k]);right=1000*(prefix['def64']-prefix[k])
    cross.append([s,d(ref[k]),sd(left),int(sum(left>0)),d(prefix[k]),sd(right),int(sum(right>0))])
for s in ['risk_32','joint_32','shrink_0','shrink_32','fixed_0']:
    for t in methods:
        if s!=t:pairsx.append(dict(policy=s,reference=t,**tests(1000*(prefix[t]-prefix[s]))))
holm(pairsx);put('prefix_pairs29',pairsx)
table('prefix29',cross)
if '--partial' in sys.argv:quit()

# Continuous and isolated tasks, each method scored with fresh decoder states.
tasknames=['req','def64','all','mse_32','end_32','gain_32','risk_32','joint_32','best_0','free_0','jfree_0']
captions=['Request','D64','Pre-bias','Rank','End','Gain','Assign','Read','Gain open','Assign open','Read open']
prior=fromfiles('generated25/streams25.csv')
ans=fromfiles('fresh/q25_books2521_pro10.csv','fresh/q25_compare2521_pro10.csv','measure28/q25_request2821_pro10.csv')
sat=fromfiles('measure28/q25_request2821_stream.csv')
for f in ['adaptive29','read29']:
    ans+=get('q25_'+f+'21_pro10')
    sat+=get('q25_'+f+'21_stream')
truth={x['item']:(x['length'],x['answer'],x['source']) for x in group(ans,'def64')}
assert len(truth)==1120
def order(x):return sorted(x,key=lambda t:(int(t['item']),int(t['seg'])))
control_ids=[(x['item'],x['seg'],x['labels'],x['ids']) for x in order(group(sat,'pro64'))]
assert len(control_ids)==192
data={};decisions=[];sample=[];check=[];deltaqa=[];task=[];longtask=[]
for name,cap in zip(tasknames,captions):
    alias={'all':'preB','req':'pro64'}.get(name,name)
    obs=sorted(group(ans,alias),key=lambda z:int(z['item']))
    assert len(obs)==1120==len({z['item'] for z in obs})
    assert all(truth[t['item']]==(t['length'],t['answer'],t['source']) for t in obs)
    logits=np.asarray([[float(r[c]) for c in 'ABCDEFGHIJ'] for r in obs])
    target=col(obs,'answer').astype(int)
    wins=(logits.argmax(1)==target).astype(int)
    assert np.array_equal(wins,col(obs,'match'))
    assert np.allclose(np.logaddexp.reduce(logits,axis=-1)-logits[np.arange(len(target)),target],col(obs,'loss'),atol=1.e-7)
    if alias in ('preB','def64'):
        z=sel(prior,alias,'stream')
        hits=sel(prior,alias,'stream','answers')
        count=sel(prior,alias,'stream','total')
    else:
        records=order(group(sat,alias))
        assert [(x['item'],x['seg'],x['labels'],x['ids']) for x in records]==control_ids
        def pool(x):return x.reshape(64,3).sum(1)
        assert np.all(pool(col(records,'labels'))==6080)
        z=pool(col(records,'labels')*col(records,'loss'))/6080
        hits=pool(col(records,'match'));count=pool(col(records,'questions'))
    assert len(z)==64 and count.sum()==1960
    sample.extend(dict(method=name,stream=i,nll=r,hits=int(hits[i]),questions=int(count[i])) for i,r in enumerate(z))
    decisions.extend(dict(method=name,item=t['item'],hit=int(wins[i]),option_loss=t['loss']) for i,t in enumerate(obs))
    data[name]=dict(stream=z,hits=hits,correct=wins,isolated=col(obs,'loss'))
for name,cap in zip(tasknames,captions):
    v=data[name]
    diff=1000*(data['def64']['stream']-v['stream'])
    disagree=v['correct']-data['def64']['correct']
    task.append([cap,d(ref[name]),d(prefix[name]),d(v['stream']),sd(diff),int(sum(diff>0)),int(v['hits'].sum()),int(v['correct'].sum())])
    longtask.append([cap,d(v['isolated'],3),int(sum(v['correct'])),int(sum(disagree>0)),int(sum(disagree<0)),int(sum(v['hits'])),d(v['stream'])])
    print('tasks',task[-1])
    for cmp in tasknames:
        if cmp==name:continue
        check.append(dict(method=name,reference=cmp,**tests(1000*(data[cmp]['stream']-v['stream']))))
        deltaqa.append(dict(method=name,reference=cmp,**tests(v['correct']-data[cmp]['correct'])))
for z in [check,deltaqa]:
    for k in tasknames:holm([x for x in z if x['method']==k])
put('stream_tests29',check);put('answer_tests29',deltaqa);put('stream29',sample);put('isolated29',decisions)
table('downstream29',task);table('answers29',longtask)

# New disjoint windows after the six 32k parents per source.
rep=get('q25_prefix29_rep')
keys=['req','def64','all','mse_32','end_32','gain_32','risk_32','joint_32']
twelve={};both=[];test=[]
for name in keys:
    cap=captions[tasknames.index(name)]
    alias={'req':'pro','all':'preB'}.get(name,name)
    rr=sel(rep,alias)
    assert len(rr)==14 and {int(t['labels']) for t in group(rep,alias)}=={2047}
    assert [t['source'] for t in group(rep,alias)]==['wiki']*10+['gsm']*4
    twelve[name]=rr
    both.extend(dict(method=name,window=j,source='wiki' if j<10 else 'gsm',nll=r) for j,r in enumerate(rr))
    v=data[name];delta=1000*(data['def64']['stream']-v['stream'])
    test.append([cap,d(ref[name]),d(prefix[name]),d(rr),d(v['stream']),sd(delta),int(sum(delta>0)),int(v['hits'].sum()),int(v['correct'].sum())])
    print('row',test[-1])
put('replication29',both)
for j in [1,2,3,4,6,7,8]:
    vals=[float(row[j]) for row in test]
    idx=vals.index(min(vals) if j<5 else max(vals))
    test[idx][j]=r'\textbf{'+str(test[idx][j])+'}'
table('primary29',test)
comparison=[];res=[]
for name in ['mse_32','end_32','gain_32','risk_32','all','req','def64']:
    cap=captions[tasknames.index(name)]
    first=1000*(prefix[name]-prefix['joint_32'])
    then=1000*(twelve[name]-twelve['joint_32'])
    allobs=np.r_[first,then]
    for l,delta in [('initial',first),('replication',then),('pooled',allobs)]:
        res.append(dict(reference=name,panel=l,**tests(delta)))
    comparison.append([cap,sd(first),int(sum(first>0)),sd(then),int(sum(then>0)),sd(allobs),int(sum(allobs>0))])
    print('read against',comparison[-1])
for key in ['initial','replication','pooled']:holm([x for x in res if x['panel']==key])
put('continuation_tests29',res)
table('repeat29',comparison)
T=get('q25_timed29')
assert len(T)==72
ts=[]
for k in ['all','end_32','mse_32','gain_32','risk_32','joint_32','best_0','jfree_0']:
    t=sel(T,k,'repetition','microseconds')
    assert len(t)==9 and np.all(t>0)
    ts.append(dict(method=k,mean_us=t.mean(),sd_us=t.std(ddof=1)))
put('timings29',ts)
for x in ts:print('time',x)
