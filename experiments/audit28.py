"""CPU audit for the fixed-code panel, threshold model, direct mean comparisons and measured throughput."""
import sys,math,csv
import numpy as np
from pathlib import Path
base=Path(__file__).resolve().parent
folder,previous,res=([base/v for v in ('measure28','generated25','generated28')] if len(sys.argv)==1 else map(Path,sys.argv[1:4]))
res.mkdir(exist_ok=True)
partial='--partial' in sys.argv
def read(f,root=folder):return list(csv.DictReader((root/(f+'.csv')).open(encoding='utf-8-sig',newline='')))
def save(f,x):
    with (res/(f+'.csv')).open('w',encoding='utf8',newline='') as file:
        g=csv.DictWriter(file,fieldnames=list(x[0]));g.writeheader();g.writerows(x)
def col(X,k):return np.array([float(x[k]) for x in X])
def tex(name,x):
    assert len(set(map(len,x)))==1 and all(str(z).strip() not in ('','--','n/a') for row in x for z in row)
    (res/(name+'.tex')).write_text(''.join(' & '.join(map(str,row))+r'\\'+'\n' for row in x),encoding='utf8')
def unit(x,n=2):return f'{float(np.mean(x)):.{n}f}'
def sd(x,n=2):return '$'+unit(x,n)+'\\pm'+unit(np.std(x,ddof=1),n)+'$'
def group(y,k):return [x for x in y if x['method']==k]
names={'mini':'Qwen2.5-1.5B','old':'Qwen2-7B','q25':'Qwen2.5-7B','mis':'Mistral-7B','ll':'Llama 3-8B','q38':'Qwen3-8B','q14':'Qwen3-14B'}
nh=[56,112,112,256,256,288,320]
pan=[];risk=[];share=[];rates=[];ds=[];heads=[];layers=[];brief=[];valid=[];vrows=[];actual=[]
for (tag,name),n in zip(names.items(),nh):
    if partial and not (folder/(tag+'_panels28.csv')).exists():continue
    X=read(tag+'_panels28')
    assert len(X)==12*n==len({(r['layer'],r['head'],r['segment']) for r in X})
    H=1+max(int(r['head']) for r in X)
    X.sort(key=lambda x:(int(x['layer']),int(x['head']),int(x['segment'])))
    def c(k):return (col(X,k)/col(X,'rows')*1000).reshape(n,12)
    def avg(k):return c(k).mean(1)
    raw,b,r=map(avg,['Draw','Dboth','Dassign'])
    delta=b-r
    pos=delta.clip(min=0)
    rates.append([name,*[unit(avg('D'+k+v)) for v in ('','3','4') for k in ['raw','both','assign']]])
    dist=lambda y:[unit(v) for v in np.percentile(y,[50,90,99])]
    dd=(c('Dboth')-c('Dassign')).mean(0)
    pan.append([name,n,*dist(b),*dist(delta),int(sum(delta>0)),sd(dd)])
    assert np.isfinite(b).all() and np.isfinite(r).all()
    for j in range(n):
        heads.append(dict(model=name,layer=j//H+1,head=j%H+1,raw=raw[j],fixed=b[j],new=r[j],gain=delta[j]))
    for j in range(n//H):
        sl=slice(j*H,(j+1)*H)
        layers.append(dict(model=name,layer=j+1,heads=H,raw=raw[sl].mean(),fixed=b[sl].mean(),new=r[sl].mean(),gain=delta[sl].mean(),wins=int((delta[sl]>0).sum())))
    i=delta.argmax()
    gains={h:avg('M'+str(h)+'both')-avg('M'+str(h)+'assign') for h in (32,64,96,128,256)}
    for j in range(n):
        for h in gains:heads[-n+j]['mass'+str(h)]=gains[h][j]
    for k in ['both','assign']:
        m=[avg('M'+str(h)+k) for h in (32,64,128,256)]
        assert all((u>=v-1.e-4).all() for u,v in zip(m,m[1:]))
    def pieces(label,ix):
        return [label,unit(delta[ix]),*[unit(100*v[ix].mean()/delta[ix].mean(),1) for v in gains.values()]]
    share.append(pieces(name,np.arange(n)))
    ix=np.arange(n)!=i
    ly=delta.reshape(-1,H).mean(1)
    ds.append([name,len(ly),sum(ly>0),*dist(ly),f'{i//H+1}/{i%H+1}',unit(100*pos[i]/pos.sum(),1),unit(delta[ix])])
    if tag=='q25':
        assert i==109 and abs(delta[i]-1006.18)<.01
        assert abs(b.mean()-97.38)<.01
        share.append(pieces('7B excl. L28 H2',ix))
        print('head removed',raw[ix].mean(),b[ix].mean(),r[ix].mean(),delta[ix].mean(),sum(delta[ix]>0),gains[64][ix].mean())
    Y=read(tag+'_risk28')
    assert len(Y)==len(ly)*12
    assert np.all(col(Y,'groups')==H*128*62)
    ratios=[100*col(Y,k).sum()/col(Y,'total').sum() for k in ('collide','offset','span','round','predict','ideal')]
    assert max(ratios)<=ratios[-1]+1.e-4
    risk.append([name,*[unit(f,2) for f in ratios]])
    actual.append(dict(model=name,test_groups=int(col(Y,'groups').sum()),quota=int(col(Y,'quota').sum()),**dict(zip(('collision','offset','span','endpoint','threshold','oracle'),ratios))))
    brief.append(dict(model=name,heads=n,positive=sum(delta>0),layers=len(ly),positive_layers=sum(ly>0),mean_raw=raw.mean(),mean_fixed=b.mean(),mean_new=r.mean(),mean_gain=delta.mean(),sum_pos=pos.sum(),share=pos[i]/pos.sum(),excl=delta[ix].mean()))

    if tag in ('mini','old','q25') and (not partial or (folder/(tag+'_val28.csv')).exists()):
        V=read(tag+'_val28');V.sort(key=lambda x:(int(x['layer']),int(x['head']),int(x['segment'])))
        assert len(V)==16*n==len(set((r['layer'],r['head'],r['segment']) for r in V))
        quota=math.ceil(.10*n)
        tbl=[]
        for k in list(V[0])[3:]:
            S=col(V,k).reshape(n,16).mean(1)
            order=np.argsort(-S,kind='stable')[:quota]
            threshold=S[order[-1]]
            mask=S>threshold
            tie=S==threshold
            w=mask.astype(float)+tie.astype(float)*(quota-mask.sum())/tie.sum()
            capture=100*np.dot(pos,w)/pos.sum()
            vrows.append(dict(model=name,score=k,k=quota,top_layer=order[0]//H+1,top_head=order[0]%H+1,capture=capture))
            if k in ['risk','riskq','end','endq','collision','mse','mseq']:tbl.append(unit(capture,1))
        valid.append([name,quota,*tbl])

print('total',len(heads),sum(t['positive'] for t in brief),len(layers),sum(t['positive_layers'] for t in brief),sum(t['test_groups'] for t in actual))
if partial:quit()
assert len(heads)==sum(nh) and len(valid)==3
for t,x in [('headpanel28',pan),('layerpanel28',ds),('partitions28',share),('rates28',rates),('screen28',risk),('prediction28',valid)]:tex(t,x)
for t,x in [('per_head28',heads),('per_layer28',layers),('by_model28',brief),('attribution28',actual),('calibration28',vrows)]:save(t,x)

# Cross-stage assets are taken from the independently checked earlier stages.
prior=base if len(sys.argv)==1 else base/'verify27'
prev=prior/'generated27'
def oldtex(f,stage=prev):
    return [s[:-2].split(' & ') for s in (stage/(f+'.tex')).read_text().splitlines() if s.endswith('\\\\')]
obs=[];test=[];ctrl=[]
short=read('loss25',previous)+read('decoder_updates27',prev)
for tag in ['mini','old','q25','mis']:
    X=read(tag+'_request2821_text')
    assert len(X)==24 and {int(t['labels']) for t in X}=={1983}
    assert {(int(t['item']),int(t['seg'])) for t in X}=={(i,j) for i in range(12) for j in [0,1]}
    a=col(sorted(X,key=lambda t:(int(t['item']),int(t['seg']))),'loss').reshape(12,2).mean(1)
    b=col(sorted([t for t in short if t['write']=='preB' and t['model']==names[tag]],key=lambda t:int(t['window'])),'nll')
    assert a.shape==b.shape
    Y=read(tag+'_prefix28')
    def val(k):
        Z=sorted(group(Y,k),key=lambda t:int(t['window']))
        assert len(Z)==12 and all(int(t['labels'])==2047 and int(t['window'])==i for i,t in enumerate(Z))
        return col(Z,'nll')
    c=val('pro');d=val('preB')
    for j in range(12):obs.append(dict(model=names[tag],window=j,short_request=a[j],short_bias=b[j],**{k:val(k)[j] for k in ('bf','raw','pre','preC','preB','pro')}))
    ctrl.append([names[tag],unit(a,5),unit(b,5),sd((b-a)*1000),*[unit(val(k),5) for k in ('bf','pre','preC','pro','preB')],sd((d-c)*1000)])
    print('control',ctrl[-1])
tex('pro28',ctrl);save('continuation28',obs)
X=read('opt_extra28')
assert len(X)==12*12*12==len(set((i['head'],i['layer'],i['window']) for i in X))
print("OPT",[(k,unit(col(X,k))) for k in ['raw','bias','mean','both','assign']],max(col(X,'bmax')))
M=read('q25_mechanism25',prior/'fresh')
M=[v for v in M if v['source']!='wiki']
def pool(x,k):return 1000*sum(col(x,k))/sum(col(x,'rows'))
x=[v for v in M if v['layer']=='27' and v['head']=='1']
assert abs((pool(x,'Draw')-pool(x,'Dcenter'))/112/(pool(M,'Draw')-pool(M,'Dcenter'))-.73739)<.0001
T=read('q25_request2821_stream')
priorT=group(read('q25_compare2521_stream',prior/'fresh'),'preB')
assert len(T)==192 and {tuple(t[k] for k in ('item','seg','ids','labels')) for t in T}=={tuple(t[k] for k in ('item','seg','ids','labels')) for t in priorT}
units=read('streams25',previous)
def order(k):return col(sorted(group(units,k),key=lambda x:int(x['stream'])),'nll')
new=[]
for j in range(64):
    x=[t for t in T if int(t['item'])==j]
    assert sum(col(x,'labels'))==6080
    new.append(col(x,'loss')@col(x,'labels')/6080)
new=np.array(new);diff=(order('mse16')-new)*1000
A=read('q25_request2821_pro10')
B={v['item']:v for v in group(read('q25_answers21_pro10',prior/'results'),'mse16')}
assert len(A)==1120==len(B) and all(B[x['item']]['answer']==x['answer'] and (x['pick']==x['answer'])==int(x['match']) for x in A)
changes=np.array([int(t['match'])-int(B[t['item']]['match']) for t in A])
print('request vs bias',sd((order('preB')-new)*1000),sum(new<order('preB')))
print('request vs d64',sd((order('def64')-new)*1000),sum(new<order('def64')))
print('answer count',int(sum(col(A,'match'))))
newrow=['Request-64',unit(new,5),(sd(diff).replace('$','$+',1) if diff.mean()>0 else sd(diff)),int(sum(diff>0)),int(sum(col(T,'match'))),int(sum(col(A,'match'))),int(sum(changes>0)),int(sum(changes<0))]
# Join the additional cases without counting repeated indices twice.
allb=read('retrieval25',previous)
def bkey(x):return (x['length'],x['task'],x['item'])
def info(x):return (x['digest'],x['gold'],x['source'])
known={bkey(x):info(x) for x in allb}
added=read('q25_babi28_8_pro')+read('q25_babi28_16_pro')
for k in ('def64','preB'):
    tmp=read('q25_babi28_16_'+k)
    assert all(bkey(t) not in known for t in tmp)
    added+=tmp
for row in added:
    assert known.setdefault(bkey(row),info(row))==info(row)
    opts=np.array([float(row[k]) for k in ('bathroom','bedroom','garden','hallway','kitchen','office')])
    assert (opts.argmax()==int(row['gold']))==int(row['match'])
    assert abs(np.logaddexp.reduce(opts)-opts[int(row['gold'])]-float(row['loss']))<1.e-7
allb+=added
assert len(allb)==len({(bkey(t),t['method']) for t in allb})
def count(z,task=None):return sum(int(x['match']) for x in z if task is None or int(x['task'])==task)
def cells(z):return [count(z,2),count(z,3),count(z),int(sum(col(z,'greedy'))),unit(col(z,'loss'),3)]
def fetch(k,n):return [x for x in allb if x['method']==k and int(x['length'])==n]
br=[];clone=[]
for k,label in [('preB','Pre-bias'),('def64','D64'),('pro','PRO-KV')]:
    y=fetch(k,8);v=fetch(k,16)
    assert len(y)==len(v)==64
    assert {(x['task'],x['item']) for x in y}=={(x['task'],x['item']) for x in v}
    br.append([label,*cells(y),*cells(v)])
    print('extension',br[-1])
    clone+=y+v
save('babi_extended28',clone)
tex('extension28',br)
tasks=oldtex('tasks27')
tasks.insert(3,[*newrow])
tex('taskstream28',[row[:8] for row in tasks])
print('task',newrow)
save('request_stream28',[dict(stream=j,nll=new[j],mse=order('mse16')[j],prebias=order('preB')[j],d64=order('def64')[j]) for j in range(64)])
speed=[]
for B in [1,4]:
    Y=read(f'mini_packed28_{B}_8192')
    def speedvalues(k):
        Z=sorted(group(Y,k),key=lambda x:int(x['repeat']))
        assert len(Z)==5 and all(int(t['repeat'])==i and abs(float(t['elapsed'])*float(t['throughput'])-64*B)<1.e-6 for i,t in enumerate(Z))
        return col(Z,'throughput')
    speed.append([B,*[sd(speedvalues(k)) for k in ('ref','tr','hom','preB')],sd(100*(speedvalues('preB')/speedvalues('ref')-1),1)])
tex('packed28',speed)
print('speed',speed)

pairs=[]
for tag,name in names.items():
    y=read(tag+'_risk28')
    for omit in ([False,True] if tag=='q25' else [False]):
        a=[x for x in y if not omit or int(x['layer'])!=27]
        def sumrow(k):
            return np.bincount(col(a,'segment').astype(int),weights=col(a,k))
        diff=100*(sumrow('predict')-sumrow('round'))/sumrow('total')
        assert len(diff)==12
        pairs.append(dict(model=name,omit_layer28=int(omit),delta_pp=diff.mean(),sd_pp=diff.std(ddof=1),wins=int((diff>0).sum()),
          **{k:100*sumrow(k).sum()/sumrow('total').sum() for k in ('predict','round','ideal')}))
save('screen_pairs28',pairs)
events=[]
for n in (8,16):
    def right(k):return {(x['task'],x['item']) for x in fetch(k,n) if int(x['match'])}
    for k in ('preB','pro'):
        w0=right('def64');w1=right(k)
        events.append(dict(split=n,method=k,ref='def64',gain=len(w1-w0),loss=len(w0-w1),both_correct=len(w0&w1),both_wrong=64-len(w0|w1)))
save('retrieval_pairs28',events)
