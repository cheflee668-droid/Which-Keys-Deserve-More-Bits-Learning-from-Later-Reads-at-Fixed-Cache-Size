"""Reproduce the additional comparisons on CPU from per-window and per-head observations."""
import sys,csv,math
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
raw,initial,base,out=map(Path,sys.argv[1:5])
partial='--partial' in sys.argv
out.mkdir(exist_ok=True,parents=True)
def load(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def read(tag,suffix,n=None):
    f=raw/(tag+'_'+suffix+'.csv')
    if partial and not f.exists():return []
    items=load(f)
    if n!=None:assert len(items)==n,(f,n,len(items))
    return items
def outcsv(name,items):
    with (out/(name+'.csv')).open('w',encoding='utf-8',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(items[0]));wr.writeheader();wr.writerows(items)
def tex(name,items):
    (out/(name+'.tex')).write_text(''.join(' & '.join(map(str,r))+'\\\\\n' for r in items),encoding='utf8')
def summary(x,p=2):
    return ('$%+.*f\\pm%.*f$'%(p,np.mean(x),p,np.std(x,ddof=1)))
def p5(x):return f'{x:.5f}'
def p2(x):return f'{x:.2f}'
def add(rows,key):return math.fsum(float(t[key]) for t in rows)
def grouped(rows,*keys):
    parts=defaultdict(list)
    for a in rows:parts[tuple(a[k] for k in keys)].append(a)
    return parts
def methodrows(rows,key):return [a for a in rows if a['method']==key]
def summarize(label,met,values):
    return dict(label=label,metric=met,n=len(values),mean=float(np.mean(values)),sd=float(np.std(values,ddof=1)),positive=int((values>0).sum()))
original=load(base/'short.csv')
orders=[('mis','Mistral-7B',256,4),('q25','Qwen2.5-7B',112,7),('ll','Llama 3-8B',256,4),('q14','Qwen3-14B',320,5)]
main=[];cert=[];endpoint=[];heads=[];qa=[];stat=[];case=[];full=[];bfs=[];pairs=[];lat=[];fuse=[];calib=[];dense=[];shortout=[];streamout=[];needle=[];abc=[];latfull=[];fast=[];Q={};trans=[]
for tag,name,H,R in orders:
    print('\n',name)
    rows=read(tag,'extra24',H*15)
    time=[t for t in rows if t['axis']=='t' and t['source']!='wiki']
    assert len(time)==H*2
    keys=grouped(time,'layer','head')
    n=add(time,'rows')
    assert n==12*62*H*R
    def count(f):
        return sum(add(z,'total9')+1.e-8*add(z,'rows')<add(z,f) for z in keys.values())
    counts=[count(k) for k in ('floor','floorO','floorC')]
    vals=[add(time,key)/n*100 for key in ('strict9','ols9','more9','morex')]
    cert.append([name,H,*counts,*[p2(v) for v in vals]])
    assert add(time,'strict9')=={'mis':345583,'q25':208496,'ll':284385,'q14':412523}[tag]
    assert add(time,'fields')==H*1984*128*12//16
    print('bound',cert[-1])
    act=read(tag,'center24',H*28)
    training=[t for t in act if t['source']=='wiki']
    held=[t for t in act if t['source']!='wiki']
    assert len(held)==H*12 and len(training)==H*16
    def rel(z):return (1-add(z,'center')/add(z,'base'))*100
    calib.append([name,p2(rel(training)),p2(rel(held)),int(add(training,'orig_collapse')),int(add(training,'resid_collapse')),int(add(held,'orig_collapse')),int(add(held,'resid_collapse'))])
    for z in [held]+([[a for a in held if (a['layer'],a['head'])==('27','1')]] if tag=='q25' else []):
        sub=z is not held
        thisname=name if not sub else 'L28 H2'
        subtime=time if not sub else keys['27','1']
        readers=len(z)*R*62
        assert add(z,'orig_fields')==add(subtime,'fields')
        assert abs(add(z,'base')-add(subtime,'d9'))<1.e-4
        assert add(z,'orig_over')==add(subtime,'overflow')==0
        assert add(subtime,'dw')==add(subtime,'d9')
        v=[add(z,a)/readers*1000 for a in ['long16','short16','long8','base']]+[add(subtime,'dx')/readers*1000]+[add(z,a)/readers*1000 for a in ['center','center5']]
        endpoint.append([thisname,p2(max(float(t['maxabs']) for t in subtime)),*[p2(a) for a in v]])
        print('factorial',endpoint[-1])
        if sub:
            print('focal collapse',add(z,'orig_collapse'),add(z,'resid_collapse'),add(z,'orig_fields')/2)
            assert add(z,'orig_collapse')==5385 and add(z,'resid_collapse')==0
            for idx in sorted({int(u['segment']) for u in z}):
                a=next(u for u in z if int(u['segment'])==idx)
                case.append([idx+1,a['source'],float(a['base'])/434*1000,float(a['center'])/434*1000,float(a['short16'])/434*1000,int(float(a['orig_collapse']))])
    X={met[0]:np.array([float(z['nll']) for z in sorted(lst,key=lambda z:int(z['window']))]) for met,lst in grouped([a for a in original if a['model']==name],'method').items()}
    for block in ['ctrl','origin','more']:
        for (key,),group in grouped(read(tag,block+'2421_text'),'method').items():
            assert len(group)==24
            item={(t['source'],int(t['item']),int(t['seg'])):float(t['loss']) for t in group}
            X[key]=np.array([np.mean([item[ds,j+(6 if ds=='worked' else 0),slot] for slot in (0,1)]) for ds in ['test','worked'] for j in range(6)])
    if not partial:assert all(m in X for m in ['center','hom','tr','tr5','pre','rr','more','clip','ols'])
    for key in ['center','hom','tr','tr5','pre','rr','more','clip','ols']:
        if key not in X:X[key]=np.zeros(12)*np.nan
    for a in X:
        assert len(X[a])==12
        for j,v in enumerate(X[a]):shortout.append(dict(model=name,method=a,window=j,nll=v))
    def contrast(a,b,keep=slice(None)):
        values=(X[a]-X[b])[keep]*1000
        stat.append(summarize(name,f'{a} minus {b}, {keep}',values))
        return summary(values)
    rawmain=['BF16','MSE','Split','Fit','tr','hom','center','clip','more','pre']
    best=min(X[j].mean() for j in rawmain[1:])
    def fmt(key):
        val=X[key].mean()
        return (r'\textbf{'+p5(val)+'}') if val==best else p5(val)
    main.append([name,*[fmt(j) for j in rawmain]])
    print('main',main[-1])
    full.append([name,*[p5(X[j].mean()) for j in ['tr','tr5','rr','pre','ols','clip','more','center','hom']]])
    pairs.append([name,contrast('tr','hom'),contrast('Split','center'),contrast('MSE','Fit'),contrast('Gain','Fit'),contrast('Fit','more')])
    print('paired',pairs[-1])
    if tag=='q25':
        print('TR paired windows',contrast('tr','hom'),int(sum(X['tr']>X['hom'])))
        assert np.all(X['tr']>X['hom'])
        for a in ['Split','wide','e5','best5','half32','rescue','splitK','splitV','Fit','center','tr','hom','new','plus']:
            if a not in X and partial:continue
            abc.append([dict(Split='Split',wide='Promote overflows',e5='E5, same axes',best5='E5, new axes',half32='FP16 halves (24 B)',rescue='Fit one key head',splitK='Fit values only',splitV='Fit keys only',Fit='Fit',center='Center',tr='TR',hom='TR-C',new='Fit+C',plus='Extended without E5')[a],p5(X[a].mean()),contrast('Split',a),sum(X['Split']>X[a])])
        assert np.array_equal(X['wide'],X['Split'])
        print('Qwen2.5 contrasts',abc)
    if tag=='q14':
        for d,s in [('WikiText',slice(0,6)),('GSM8K',slice(6,12)),('Pooled',slice(0,12))]:
            dense.append([d,*[contrast(a,b,s) for a,b in [('BF16','Axis'),('MSE','Axis'),('MSE','axisK'),('MSE','axisV'),('MSE','Fit')]]])
        print('Qwen3 Axis',dense)
    q0=read(tag,'native2421_pro10',1120)
    allq=load(initial/(tag+'_answers21_pro10.csv'))
    d0={int(t['item']):t for t in q0}
    assert len(d0)==1120
    for t in allq:
        ref=d0[int(t['item'])]
        assert all(t[k]==ref[k] for k in ('answer','length','source'))
        for u in (t,ref):
            assert int(u['pick'])==np.argmax([float(u[l]) for l in 'ABCDEFGHIJ'])
            assert int(u['match'])==(u['pick']==u['answer'])
    sub=methodrows(allq,'fit16')
    hits=[int(add(q0,'match'))]+[int(add(methodrows(allq,s),'match')) for s in ['mse16','end16','fit16']]
    tail=np.array([100*(1+(int(t['length'])-1)%64)/int(t['length']) for t in q0])
    changes=[int(t['match'])-int(d0[int(t['item'])]['match']) for t in sub]
    subdiff=[100*(add(z,'match')-add([d0[int(t['item'])] for t in z],'match'))/80 for z in grouped(sub,'source').values()]
    qa.append([name,*hits,changes.count(1),changes.count(-1),summary(subdiff),p2(tail.mean())])
    print('QA',qa[-1])
    basegam=load(initial/(tag+'_games21_stream.csv'))
    stream=basegam.copy()
    if tag in ('mis','q25'):
        stream+=load(initial/(tag+'_rest21_stream.csv'))+read(tag,'bfrest2421_stream')
    if tag=='q25':
        stream+=read(tag,'origin2421_stream')+read(tag,'follow2421_stream')+read(tag,'rawtr2421_stream')
    if tag=='q14':stream+=read(tag,'axes2421_stream')
    vals={}
    for (key,),seq in grouped(stream,'method').items():
        vals[key]=[]
        for (idx,),lst in sorted(grouped(seq,'item').items(),key=lambda x:int(x[0][0])):
            assert len(lst)==3 and int(idx)==len(vals[key]) and add(lst,'labels')==6080
            value=sum(float(t['labels'])*float(t['loss']) for t in lst)/6080
            vals[key].append(value)
            streamout.append(dict(model=name,method=key,stream=idx,nll=value,answers=int(add(lst,'match')),total=int(add(lst,'questions'))))
        vals[key]=np.asarray(vals[key])
    for a in grouped(stream,'item','seg').values():
        assert len(set(t['ids'] for t in a))==1
    for name2 in ['fit4','axes','hom','new','fit16','end16','mse16']:
        if name2 not in vals:continue
        for length in (16,64):
            if len(vals[name2])>=length and len(vals['fit16'])>=length:
                q=vals[name2][:length];f=vals['fit16'][:length];v=vals['mse16'][:length]
                save=(f-q)*1000
                print('stream',name2,length,p5(q.mean()),'vs Fit',summary(save),'vs MSE',summary(1000*(v-q)),int((save>0).sum()))
                stat.append(summarize(name,'Fit minus '+name2+' streams '+str(length),save))
    if tag=='q25' and 'tr' in vals:
        sav=1000*(vals['tr']-vals['hom'])
        print('TR paired streams',summary(sav),int((sav>0).sum()))
        stat.append(summarize(name,'TR minus TR-C streams',sav))
    if tag in ('q25','q14'):
        for key,label in ([('tr','TR'),('hom','TR-C'),('new','Fit+C')] if tag=='q25' else [('axes','Axis')]):
            if key not in vals or len(vals[key])!=(64 if tag=='q25' else 16):continue
            a=vals[key]
            ans=int(add(methodrows(stream,key),'match'))
            trans.append([name,label,len(a),p5(a.mean()),summary((vals['mse16']-a)*1000),summary((vals['fit16']-a)*1000),int(sum(vals['mse16']>a)),ans,int(add(methodrows(stream,key),'questions'))])
    if tag in ('mis','q25') and len(vals['ref'])==64:
        keys=['ref','mse16','end16','fit16','fitmix16']
        answers=[int(add(methodrows(stream,key),'match')) for key in keys]
        count=int(add(methodrows(stream,'ref'),'questions'))
        bfs.append([name,count,*answers,p5(vals['ref'].mean()),p5(vals['fit16'].mean())])
    if not partial:
        if tag=='q25':assert len(vals['new'])==len(vals['hom'])==64
        if tag=='q14':assert len(vals['axes'])==16
        if tag in ('mis','q25'):assert len(vals['ref'])==64
    for B,T in [(1,2048),(1,8192),(4,2048),(4,8192)]:
        d=read(tag,f'lat24_{B}_{T}')
        if not d and partial:continue
        assert len(d)==(5 if tag=='q14' else 4)*4*5
        assert all(int(u['packed'])==B*(T-64)*(8 if tag!='q25' else 4)*128*5//8 for u in d)
        assert all(int(u['buckets'])==2 for u in d if u['method']!='fit16')
        av={a:np.array([np.median([float(t['amortized_us']) for t in items]) for items in grouped(methodrows(d,a),'layer').values()]) for a in ['two','tr','tr5','fit16']}
        lat.append([name,B,f'{T:,}',*[f'{np.mean(v):.1f}' for v in av.values()],summary((av['fit16']/av['tr']-1)*100,1)])
        if tag=='q25':
            d=read(tag,f'fused24_{B}_{T}')
            if not d and partial:continue
            assert len(d)==40
            for (center,),rows in grouped(d,'center').items():
                v=grouped(rows,'layer')
                def blocks(k):return np.array([np.median([float(t[k]) for t in items]) for items in v.values()])
                w=blocks('seal')/64
                unf=blocks('materialize')+w
                mix=blocks('fused')+w
                fuse.append([B,f'{T:,}',int(center),f'{np.mean(unf):.1f}',f'{np.mean(mix):.1f}',summary(100*(mix/unf-1),1),f'{100*max(float(a["relative_error"]) for a in rows):.3f}'])
                assert max(float(a['relative_error']) for a in rows)<.015
            d=read(tag,f'fast24_{B}_{T}')
            if not d and partial:continue
            assert len(d)==56
            for (center,),rows in grouped(d,'center').items():
                v=grouped(rows,'layer')
                def blocks(k):return np.array([np.median([float(t[k]) for t in items]) for items in v.values()])
                w=blocks('seal')/64
                unf=blocks('materialize')+w
                mix=blocks('fused')+w
                fast.append([B,f'{T:,}',int(center),f'{np.mean(unf):.1f}',f'{np.mean(mix):.1f}',summary(100*(mix/unf-1),1),f'{100*max(float(a["relative_error"]) for a in rows):.3f}'])
                assert max(float(a['relative_error']) for a in rows)<.015
                assert max(float(a['max_error']) for a in rows)<.01
if trans:tex('transfer24',trans)
if fast:tex('fast24',fast)
if not partial:assert len(trans)==4 and len(fast)==8
for f,rows in [('main24',main),('cert24',cert),('endpoint24',endpoint),('calcenter24',calib),('paired24',pairs),('extra24',full),('qa24',qa),('dense24',dense),('bfs24',bfs),('lat24',lat),('fused24',fuse),('abc24',abc)]:
    if rows:tex(f,rows)
need=read('q25','needle24_16384')+read('q25','cneedle24_16384')
for group in grouped(need,'item').values():
    assert len({(u['digest'],u['gold'],u['location']) for u in group})==1
for (m,),z in grouped(need,'method').items():
    assert len(z)==16 and {int(t['item']) for t in z}==set(range(16))
    assert all((t['gold']==t['greedy'])==bool(int(t['correct'])) for t in z)
    needle.append([dict(ref='BF16',fit16='Fit',mse16='MSE',tr='TR',hom='TR-C')[m],*[int(add([t for t in z if int(t['item'])%4==i],'correct')) for i in range(4)],int(add(z,'correct')),p2(add(z,'prefix')/16)])
if needle:tex('needle24',needle)
if not partial:assert len(needle)==5
print('retrieval',needle,'fused',fuse,'bf',bfs)
outcsv('short24',shortout)
outcsv('stream24',streamout)
outcsv('contrasts24',stat)
outcsv('focal24',[dict(window=j,source=s,E4=x,center=y,half=z,merged=n) for j,s,x,y,z,n in case])

repair=read('q25','repair24')
if repair:
    assert len(repair)==12*112
    repairrows=[]
    for name,z in [('All',repair),('L28 H2',[a for a in repair if (a['layer'],a['head'])==('27','1')])]:
        assert add(z,'merges')==(33808 if name=='All' else 5385)
        for policy in ['orig','merged','other','both','half']:
            D,W=[add(z,k+policy)*1000/(434*len(z)) for k in 'DW']
            print('repair',name,policy,D,W)
            assert 0<=W<=D
            repairrows.append([name,dict(orig='Unchanged',merged='Merged only',other='Others only',both='All groups',half='FP16 halves')[policy],p2(D-W),p2(W),p2(D)])
    tex('repair24',repairrows)
    coords=[]
    for idx in range(1,13):
        z=next(t for t in repair if (t['layer'],t['head'],int(t['segment'])-15)==('27','1',idx))
        for k in ['orig','merged','other','both']:
            coords.append((idx,k,float(z['D'+k])*1000/434))
    (out/'chart24.tex').write_text(''.join(r'\def\case'+k+'{'+''.join('(%d,%.6f)'%(i,y) for i,m,y in coords if m==k)+'}\n' for k in ['orig','merged','other','both']),encoding='utf8')

answers0=read('q25','origin2421_pro10')
if answers0:
    native=read('q25','native2421_pro10')
    allq=load(initial/'q25_answers21_pro10.csv')
    data=grouped(answers0+allq+native,'method')
    keys=dict(ref='BF16',tr='TR',hom='TR-C',center='Center',new='Fit+C',fit16='Fit',mse16='MSE',end16='Ends')
    gold={a['item']:a for a in native}
    bymethod={}
    answersout=[]
    detailsq=[]
    for (a,),z in data.items():
        assert len(z)==1120 and {t['item'] for t in z}==set(gold)
        bymethod[a]={t['item']:t for t in z}
        for b in z:
            assert all(b[k]==gold[b['item']][k] for k in ('source','length','answer'))
            assert int(b['pick'])==np.argmax([float(b[l]) for l in 'ABCDEFGHIJ'])
            assert int(b['match'])==int(b['pick']==b['answer'])
    for a in keys:
        if partial and a not in bymethod:continue
        x=bymethod[a]
        delta={}
        for baseline in ('tr','ref'):
            q=bymethod[baseline]
            dif=[int(x[j]['match'])-int(q[j]['match']) for j in gold]
            bysubj=[100*sum(int(x[j]['match'])-int(q[j]['match']) for j in gold if x[j]['source']==s)/80 for s in sorted({u['source'] for u in native})]
            delta[baseline]=[dif.count(1),dif.count(-1),summary(bysubj)]
        correct=sum(int(x[j]['match']) for j in gold)
        answersout.append([keys[a],correct,p2(100*correct/1120),*delta['tr'],*delta['ref']])
        print('item qa',answersout[-1])
        detailsq.append(dict(method=keys[a],correct=correct,fix_tr=delta['tr'][0],lose_tr=delta['tr'][1],fix_native=delta['ref'][0],lose_native=delta['ref'][1]))
    tex('isolated24',answersout)
    outcsv('answers24',detailsq)
