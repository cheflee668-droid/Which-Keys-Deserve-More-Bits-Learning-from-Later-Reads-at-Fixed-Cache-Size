from pathlib import Path
import csv,sys,numpy as np,math
root=Path(__file__).resolve().parent
if len(sys.argv)>1:root,data,out=map(Path,sys.argv[1:4])
else:data,out=root/'measure31',root/'generated31'
out.mkdir(exist_ok=True)
preview='--preview' in sys.argv
def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def rows(prefix):return read(data/(prefix+'.csv'))
def prev(n,prefix):return read(root/f'generated{n}'/(prefix+'.csv'))
def write(k,x):
    if not x:return
    with (out/(k+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(x[0]));w.writeheader();w.writerows(x)
def table(k,x):
    if not x:return
    assert len(set(map(len,x)))==1 and all(str(e).strip() not in ('','--','nan','None') for t in x for e in t)
    (out/(k+'.tex')).write_text(''.join(' & '.join(map(str,t))+r'\\'+'\n' for t in x),encoding='utf8')
def holm(arr):
    p=0.
    for j,t in enumerate(sorted(arr,key=lambda t:t['p_sign'])):
        p=max(p,min(1.,t['p_sign']*(len(arr)-j)));t['holm']=p
def val(v,n=5):return f'{np.mean(v):.{n}f}'
def mean_sd(x):return '$'+f'{x.mean():+0.2f}'+r'\pm'+val(x.std(ddof=1),2)+'$'
def sub(a,**filters):return [x for x in a if all(x[k]==v for k,v in filters.items())]
def col(a,k):return np.array([float(x[k]) for x in a])
def series(a,n,k='nll',idx='window'):
    z=sorted(a,key=lambda x:int(x[idx]))
    assert [int(x[idx]) for x in z]==list(range(n))
    return col(z,k)
def score(data,method):
    x=sorted(sub(data,method=method),key=lambda t:(int(t['item']),int(t['seg'])))
    assert [(int(t['item']),int(t['seg']),int(t['labels'])) for t in x]==[(i,j,1983) for i in range(12) for j in range(2)]
    assert all(t['source']==('test' if int(t['item'])<6 else 'worked') for t in x)
    return col(x,'loss').reshape(12,2).mean(1)
def boot(n,strata):
    rng=np.random.default_rng(73109+n)
    d=n//strata
    return np.concatenate([rng.integers(i*d,(i+1)*d,size=(20000,d)) for i in range(strata)],axis=1)
index={12:boot(12,2),128:boot(128,1)}
def paired(key,name,first,second,x,ids=None):
    if ids is None:ids=index[len(x)]
    n0=len(x)
    wins=int(sum(x>0));losses=int(sum(x<0));n=wins+losses
    p=min(1.,2*sum(math.comb(n,i) for i in range(min(wins,losses)+1))/2**n)
    lo,hi=np.quantile(x[ids].mean(1),(.025,.975))
    return dict(family=key,model=name,first=first,second=second,n=n0,diff=x.mean(),sd=x.std(ddof=1),positive=wins,negative=losses,p_sign=p,q025=lo,q975=hi)
def interval(x):
    return '$['+f"{x['q025']:+.2f}, {x['q975']:+.2f}"+']$'
def summary(x,d=2):return '$'+val(x,d)+r'\pm'+val(x.std(ddof=1),d)+'$'
names={'mini':'Qwen2.5-1.5B','old':'Qwen2-7B','q25':'Qwen2.5-7B','mis':'Mistral-7B','ll':'Llama 3-8B','q38':'Qwen3-8B','q14':'Qwen3-14B'}
layers=[28,28,28,32,32,36,40]
heads=[2,4,4,8,8,8,8]
sweep=[f'{c}{a}' for c in 'BIO' for a in (85,90,95,98)]+['V79','V85','V90','V98','V100','NF','F','B79','I79','O79']
shorts=prev(30,'paired30');native=prev(30,'native30')
def has(t):return (data/(t+'.csv')).is_file()
def order(a,model,field):
    return series(sub(a,model=model),12,field)
def agreement(x,y,tolerance=2.e-5):
    assert np.max(np.abs(x-y))<tolerance,(x,y)
summ=[];windows=[];tests=[];counts=[];cohorts=[];radii=[];trials=[];boot_rows=[];raw=[]
for i,(tag,name) in enumerate(names.items()):
    if preview and (not has(tag+'_sweep3121_text') or len(rows(tag+'_sweep3121_text'))!=24*22 or not has(tag+'_count31')):continue
    original={f:order(shorts,name,f) for f in ['ref','uniform','preB','contract','outside','inside','full','clip','raw','post64']}
    sample=rows(tag+'_sweep3121_text')
    assert len(sample)==24*22
    x={f:score(sample,f) for f in sweep}
    for f,k in zip(['F','I79','O79','B79'],['uniform','inside','outside','contract']):
        agreement(x[f],original[k])
    x['V95']=x['F']; x['Vref']=x['V100']
    cnt=rows(tag+'_count31')
    assert len(cnt)==layers[i]*12
    assert sorted((int(t['layer']),int(t['window'])) for t in cnt)==[(i0,j) for i0 in range(layers[i]) for j in range(12)]
    assert all(int(t['groups'])==31*heads[i]*256 for t in cnt)
    selected=np.array([col(sub(cnt,window=str(j)),'clipped').sum()/col(sub(cnt,window=str(j)),'groups').sum() for j in range(12)])
    mses=np.array([col(sub(cnt,window=str(j)),'mse').mean() for j in range(12)])
    agreement(mses,order(native,name,'mse_clip'))
    loss=(original['clip']-original['full'])*1000
    if tag in ('mini','old'):file=root/'measure29'/f'{tag}_base2921_text.csv'
    else:file=(data if tag=='q38' else root/'results')/f'{tag}_def21_18_kv8_text.csv'
    if preview and not file.exists():continue
    d64=score(read(file),'def64')
    x.update(D64=d64,BF16=original['ref'],PreBias=original['preB'])
    for j in range(12):
        windows.append(dict(model=name,window=j,**{t:x[t][j] for t in x},frac=selected[j],excess=loss[j]))
    counts.append(dict(model=name,groups=int(col(cnt,'groups').sum()),selected=int(col(cnt,'clipped').sum()),rho_fraction=selected.mean(),sd=selected.std(ddof=1),excess=loss.mean(),penalty_sd=loss.std(ddof=1)))
    summ.append([name,*[val(x[k]) for k in ('BF16','PreBias','F','I79','B79','D64')],val(100*selected,2),mean_sd(loss)])
    print(name,'clip/penalty',round(selected.mean(),5),round(loss.mean(),2),'F/DEF',val(x['F']),val(d64),'gap',val((x['F']-x['BF16'])*1e3,2))
    radii.append([name,*[val(1e3*(x[t]-x['F']),2) for t in ('B79','B85','B90','B95','B98','I85','I90','I95','I98','NF')]])
    trials.append([name,*[val(1e3*(x[t]-x['F']),2) for t in ('O79','O85','O90','O95','O98')],*[val(1e3*(x[t]-x['Vref']),2) for t in ('V79','V85','V90','V95','V98')]])
    for c in 'BIOV':
        base=x['F' if c!='V' else 'Vref']
        for a in [79,85,90,95,98,100]:
            d=(x[c+str(a)]-base if a!=100 else base-base)*1000
            raw.append(dict(model=name,arm=c,alpha=a,mn=d.mean(),sd=d.std(ddof=1)))
            if a!=100:tests.append(paired('key' if c!='V' else 'value',name,c+str(a),'Full' if c!='V' else 'V100',d))
    tests.append(paired('key',name,'NF','Full',(x['NF']-x['F'])*1000))
    xb=paired('adaptive',name,'Gain+','Gain',loss)
    xi=paired('inner',name,'Inner','Both',(x['I79']-x['B79'])*1000)
    xf=sub(tests,model=name,first='I79')[0]
    tests.extend([xb,xi])
    boot_rows.append([name,summary(loss),interval(xb),mean_sd((x['I79']-x['F'])*1000),interval(xf),val((x['F']-x['BF16'])*1000,2)])
    cohorts.append([name,*[val(x[f]) for f in ('B95','B98','V100','NF')]])
for group in set(x['family'] for x in tests):holm(sub(tests,family=group))
if summ:
    print('rho correlation',np.corrcoef(col(counts,'rho_fraction'),col(counts,'excess'))[0,1] if len(counts)>1 else 'one')
    print('holm successes',[(t['model'],t['first'],round(t['diff'],2),t['holm']) for t in tests if t['family']=='key' and t['diff']<0 and t['holm']<.05])
    for c in 'BIOV':
        parts=[sub(raw,arm=c,alpha=a) for a in (79,85,90,95,98)]
        print(c,'means',[round(col(q,'mn').mean(),2) for q in parts],'wins',[sum(col(q,'mn')<0) for q in parts])
table('summary31',summ);table('gridscan31',radii);table('vscan31',trials);table('boot31',boot_rows)
write('sweep31',windows);write('sweep_tests31',tests);write('counts31',counts);write('sensitivity31',raw)
for dst,src in [('repeat','repeat29'),('answers','answers29'),('task','task30'),('long','long30')]:
    s=(root/f'generated{src[-2:]}'/(src+'.tex')).read_text(encoding='utf8')
    (out/(dst+'31.tex')).write_text(s.replace('Request &','PRO-KV &').replace('One post &','FP16 post &').replace('One pre &','FP16 pre &').replace('One K and V &','FP16 K and V &'),encoding='utf8')
docs=[];doc_tests=[];doc_rows=[];doc_ci=[]
for tag in ('mini','ll','q25','q38'):
    name=names[tag]
    if preview and (not has(tag+'_confirm3121_text') or len(rows(tag+'_confirm3121_text'))!=128*13):continue
    doc=rows(tag+'_confirm3121_text')
    methods=['ref','F','B79','I79','B95','I95','O95','V79','V95','V100','M79','M95','NF']
    assert len(doc)==len(methods)*128
    assert all(int(x['length'])==192 and int(x['labels'])==127 and int(x['seg'])==0 for x in doc)
    ref=sorted(set(int(x['item']) for x in doc))
    assert len(ref)==128
    z={}
    for t in methods:
        rec=sorted(sub(doc,method=t),key=lambda z:int(z['item']))
        assert [int(y['item']) for y in rec]==ref
        z[t]=col(rec,'loss')
    assert np.array_equal(z['F'],z['V95'])
    for j,key in enumerate(ref):docs.append(dict(model=name,story=key,**{m:z[m][j] for m in z}))
    for x,y in [('B79','F'),('I79','F'),('I79','B79'),('B95','F'),('I95','F'),('O95','F'),('V79','V100'),('M79','V100'),('M95','V100'),('V95','V100'),('NF','F')]:
        doc_tests.append(paired('story',name,x,y,1000*(z[x]-z[y])))
    doc_rows.append([name,*[val(z[k0]) for k0 in ('ref','F','B79','B95','I79','I95','O95','V79','V100','NF')]])
    for s,t in [('B79','F'),('B95','F'),('V79','V100'),('M79','V100')]:
        v=sub(doc_tests,model=name,first=s,second=t)[0]
        doc_ci.append([name,{'B79':'Keys, 0.794','B95':'Keys, 0.95','V79':'Values, zero','M79':'Values, midpoint'}[s],mean_sd(1000*(z[s]-z[t])),interval(v),v['positive']])
    print('held',name,*[(s,round((z[s]-z[t]).mean()*1000,2)) for s,t in [('B79','F'),('I79','F'),('B95','F'),('V79','V100'),('V95','V100'),('M79','V100')]])
holm(doc_tests)
write('story31',docs);write('story_tests31',doc_tests);table('stories31',doc_rows);table('docci31',doc_ci)
wider=[];high=[];htest=[];sinks=[];ntest=[];tasks=[];answers=[];taskmt=[]
for tag in ('q25','ll'):
    if preview and (not has(tag+'_rate3121_text') or len(rows(tag+'_rate3121_text'))!=24*20):continue
    name=names[tag];d=rows(tag+'_rate3121_text')
    X={x:score(d,x) for x in sorted(set(t['method'] for t in d))}
    assert len(X)==20
    base=order(shorts,name,'uniform')
    X['F']=base;X['I79']=order(shorts,name,'inside')
    for j in range(12):wider.append(dict(model=name,window=j,**{t:X[t][j] for t in X}))
    for b in (3,4):
        for typ in ('dense','mixed'):
            keys=[typ+str(b)+t for t in ('full','clip','inner','mild')]
            x,y,z,t=[X[s] for s in keys]
            for alt in keys[1:]:htest.append(paired('bits',name,alt,keys[0],(X[alt]-x)*1000))
            high.append([name,typ.title(),b,8*b+4 if typ=='dense' else 20,*[val(s) for s in (x,y,z,t)],mean_sd((y-x)*1000),mean_sd((t-x)*1000)])
    sinks.append([name,*[val(X[f]) for f in ['F','I79','sinkK','sinkKV','shared','sparse']],mean_sd((X['sinkKV']-X['I79'])*1000),mean_sd((X['sparse']-X['I79'])*1000)])
    for alt in ['sinkK','sinkKV','shared','sparse']:htest.append(paired('exception',name,alt,'I79',(X[alt]-X['I79'])*1000))
for fam in ['bits','exception']:holm(sub(htest,family=fam))
write('rates31',wider);write('rates_tests31',htest);table('higher31',high);table('retention31',sinks)
print('higher',high);print('exceptions',sinks)
for tag in ('q25','mis','q38'):
    if preview and not has(tag+'_needle31'):continue
    name=names[tag];d=rows(tag+'_needle31')
    modes=['BF','F','I79','B79','B95','D64']
    assert len(d)==len(modes)*96
    def key(s):return int(s['doc']),int(s['bin'])
    ys={a:sorted(sub(d,mode=a),key=key) for a in modes}
    assert len({x['sha'] for x in d})==12
    for a,y in ys.items():
        assert [key(t) for t in y]==[(u,j) for u in range(12) for j in range(8)]
        assert all(t[k]==v[k] for t,v in zip(y,ys['BF']) for k in ('sha','depth','answer'))
        assert all(len(set(x['tail'] for x in sub(y,doc=str(j))))==1 for j in range(12))
    acc=lambda z:(col(z,'pred')==col(z,'answer')).astype(float)
    for a in modes:
        z=ys[a]
        u=col(z,'correct');ac=acc(z)
        # When logits tie, vocabulary and palette argmax can resolve differently.
        assert all(float(t['choice'])>=math.log(2)-1.e-6 and int(t['pred'])<int(t['answer']) for t in z if t['correct']=='1' and t['pred']!=t['answer'])
        cap={'BF':'BF16','F':'Full','B79':'Both (0.794)','B95':'Both (0.95)','I79':'Inner','D64':'D64'}[a]
        tasks.append([name,cap,int(u.sum()),int(ac.sum()),val(col(z,'nll'),3),val(col(z,'tail')),*(int(t.sum()) for t in np.split(u.reshape(12,8),4,axis=1))])
        answers.extend(z)
        if a!='F':
            for metric,v,base in [('greedy',u,col(ys['F'],'correct')),('choice',ac,acc(ys['F'])),('answerNLL',col(z,'nll'),col(ys['F'],'nll')),('tail',col(z,'tail'),col(ys['F'],'tail'))]:
                q=paired(metric,name,a,'F',(v-base).reshape(12,8).mean(1))
                ntest.append(q)
                if metric=='greedy':taskmt.append([name,cap,int(sum(v>base)),int(sum(v<base)),mean_sd(100*(v-base).reshape(12,8).mean(1)),interval({k:q[k]*100 for k in ['q025','q975']})])
for f in set(t['family'] for t in ntest):holm(sub(ntest,family=f))
write('retrieval31',answers);write('retrieval_tests31',ntest);table('retrieval31',tasks);table('transition31',taskmt)
print('retrieval',tasks)
# Plot the exact radius (only the table headers round it).
if len(summ)==7:
    def coords(c):
        return [(a,np.array([float(y['mn']) for y in sub(raw,arm=c,alpha=a)])) for a in [79,85,90,95,98,100]]
    figure=[]
    for c in 'BIOV':
        seq=coords(c)
        for i,model in enumerate(names.values()):
            assert all([y['model'] for y in sub(raw,arm=c,alpha=a)][i]==model for a,v in seq)
        for a,v in seq:assert len(v)==7
        for i in range(8):
            y=' '.join('('+('0.7937980797682019' if a==79 else f'{a/100:.2f}')+','+str(round(float(val0[i] if i<7 else val0.mean()),5))+')' for a,val0 in seq)
            figure.append(r'\expandafter\def\csname sweep'+c+str(i)+r'\endcsname{'+y+'}')
    (out/'curve31.tex').write_text('\n'.join(figure)+'\n',encoding='utf8')
    assert len(windows)==84 and len(tests)==161
if not preview:
    assert (len(summ),len(docs),len(answers),len(wider))==(7,512,1728,24)
    book=rows('q38_def18')
    for rate in [4.,5.,5.5]:
        q=sub(book,target=str(rate))
        assert set(col(q,'layer'))==set(range(36)) and len(q)==36*512 and col(q,'bit').mean()==rate
    print('All endpoint checks passed.')

# Figure 2 uses fresh labels after endpoint storage, not frozen labels.
positive=np.array([2**-9*k for k in range(8)]+[2.**(e-7)*(1+k/8) for e in range(1,16) for k in range(8) if (e,k)!=(15,7)])
finite=np.unique(np.r_[-positive,positive])
def e4(x):return finite[np.argmin(abs(finite-x))]
def nearest(x,origin):
    ends=[e4(s-origin)+origin for s in x]
    levels=np.linspace(*ends,4)
    labels=np.argmin(abs(levels[:,None]-x),axis=0)
    assert list(labels)==[0,3]
    return levels[labels]
ends=np.array([[288,320],[292,324]])
for mid,target in [(0,np.tile(ends[0],(2,1))),(306,ends)]:
    decoded=np.array([nearest(y,mid) for y in ends])
    assert np.array_equal(decoded,target)
    assert round(100/(1+np.exp((decoded[1,0]-decoded[0,0])/4)),1)==(50 if mid==0 else 26.9)

if not preview:
    assert int(sum(t['groups'] for t in counts))==133324800
    a,b=col(counts,'rho_fraction'),col(counts,'excess')
    assert np.argmax(b)==4
    corr=lambda u,v:float(np.corrcoef(u,v)[0,1])
    rows0=[dict(omitted=counts[j]['model'] if j>=0 else 'none',correlation=corr(a if j<0 else np.delete(a,j),b if j<0 else np.delete(b,j))) for j in range(-1,7)]
    write('leave_one_out31',rows0)
    assert round(rows0[0]['correlation'],2)==.47 and round(rows0[5]['correlation'],2)==-.15
    assert all(16+6+16+4+59*2==160 and b*n+(b-2)*n+2*(128-(b-1)*n)==256 for b,n in [(4,42),(3,64)])
    assert 16+2*63+16+2==160 and 16+54*2.25+9*2.5==160
    assert abs((192-math.sqrt(4224))/160-0.7937980797682019)<1.e-12
