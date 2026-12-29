"""Endpoint interventions. Rebuild after running the first seven stages."""
from pathlib import Path
import csv,sys,numpy as np,math
root=Path(__file__).resolve().parent
if len(sys.argv)>1:root,data,out=map(Path,sys.argv[1:4])
else:data,out=root/'measure30',root/'generated30'
out.mkdir(exist_ok=True)
def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def rows(prefix):return read(data/(prefix+'.csv'))
def prev(n,prefix):return read(root/f'generated{n}'/(prefix+'.csv'))
def write(k,x):
    with (out/(k+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(x[0]));w.writeheader();w.writerows(x)
def table(k,x):
    assert len(set(map(len,x)))==1 and all(str(e).strip() not in ('','--','nan','None') for t in x for e in t)
    (out/(k+'.tex')).write_text(''.join(' & '.join(map(str,t))+r'\\'+'\n' for t in x),encoding='utf8')
def stats(x):
    wins=sum(x>0);losses=sum(x<0);n=int(wins+losses)
    p=min(1.,2*sum(math.comb(n,i) for i in range(int(min(wins,losses))+1))/2**n)
    return dict(diff=x.mean(),sd=x.std(ddof=1),positive=wins,negative=losses,p_sign=p)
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
    return col(x,'loss').reshape(12,2).mean(1)
def local(a,n):
    x=sorted(a,key=lambda t:(int(t['layer']),int(t['window'])))
    assert [(int(t['layer']),int(t['window'])) for t in x]==[(i,j) for i in range(n) for j in range(12)]
    z={k:col(x,k).reshape(n,12).mean(0) for k in x[0] if k not in ('layer','window')}
    assert all(np.isfinite(y).all() for y in z.values())
    return z
H=prev(28,'by_model28');screen=prev(28,'screen_pairs28')
old=prev(25,'loss25')+prev(27,'decoder_updates27')
short=prev(29,'short29');width=prev(29,'width29')
names={'mini':'Qwen2.5-1.5B','old':'Qwen2-7B','q25':'Qwen2.5-7B','mis':'Mistral-7B','ll':'Llama 3-8B','q38':'Qwen3-8B','q14':'Qwen3-14B'}
fmt=['post64','pre64','both64']
surgery=['full','clip','repair','only','shift','first','front','next']
fixed=['uniform','contract','inside','outside']
comp=[('clip','full'),('clip','repair'),('shift','repair'),('only','full'),('clip','first'),('next','front'),('contract','uniform'),('contract','inside'),('outside','uniform'),('inside','uniform'),('raw','post64'),('preB','pre64'),('inside','pre64')]
tab1=[];tab2=[];Tbase=[];Tprobe=[];Tcut=[];Twhole=[];Tbin=[];Tfixed=[];Tgrid=[];tests=[];scores=[];L=[];Z=[];Q={};N={}
for tag,model in names.items():
    first=sub(H,model=model)[0]
    advantage=sub(screen,model=model,omit_layer28='0')[0]
    meas=rows(tag+'_paired3021_text')
    grid=rows(tag+'_levels3021_text')
    v={t:score(meas,t) for t in fmt+surgery if sub(meas,method=t)}
    v.update({t:score(grid,t) for t in fixed})
    if 'full' not in v:
        assert tag in ('mini','old','q25','mis')
        v['full']=series(sub(short,model=model,method='best_0'),12)
        v['clip']=series(sub(width,model=model,method='fit_0'),12)
    for t in ('raw','pre','preB','bias','int','preC','ref'):
        v[t]=series(sub(old,model=model,write=t),12)
    assert all(np.isfinite(t).all() for t in v.values())
    a=local(rows(tag+'_probe30'),int(first['layers']))
    b=local(rows(tag+'_odds30'),int(first['layers']))
    for k in set(a)&set(b):assert np.allclose(a[k],b[k],rtol=1e-5,atol=3.e-5),(tag,k,a[k],b[k])
    a.update(b)
    assert np.allclose(a['extra_ext']+a['extra_other'],a['mse_clip']-a['mse_full'],atol=1.e-6)
    for k in ['full','clip']+fixed:
        assert (a['binary_'+k]<=a['kl_'+k]+1e-4).all()
    for j in range(12):
        scores.append(dict(model=model,window=j,**{k:v[k][j] for k in sorted(v)}))
        L.append(dict(model=model,window=j,**{k:a[k][j] for k in a}))
    Z.append(dict(model=model,**{k:t.mean() for k,t in a.items()}))
    for x,y in comp:tests.append(dict(model=model,first=x,second=y,**stats(1000*(v[x]-v[y]))))
    def nll(*keys):return [val(v[k]) for k in keys]
    def F(k,n=2):return val(a[k],n)
    def K(*keys):return [F('kl_'+s) for s in keys]
    def F2(k,n):return val(float(first[k]),n)
    tab1.append([model,'Yes' if tag in ('mini','old','q25') else 'No',F2('mean_gain',2),val(float(first['share'])*100,1),F2('excl',2),val(float(advantage['delta_pp']),2),*nll('post64','raw','pre64','preB')])
    tab2.append([model,val(100*(1-a['mse_clip'].mean()/a['mse_full'].mean()),1),F('odds_clip'),*K('full','clip','ext_repair'),mean_sd(1000*(v['clip']-v['full'])),mean_sd(1000*(v['clip']-v['repair']))])
    Tbase.append([model,*nll('ref','both64','post64','raw','int','bias','pre64','pre','preB')])
    Tprobe.append([model,val(100*a['ext_fraction'].mean(),2),F('mse_full',5),F('mse_clip',5),F('extra_ext',5),F('extra_other',5),*K('full','clip','ext_repair','ext_only')])
    Tbin.append([model,val(100*a['mass_top'].mean(),1),val(100*a['top_first'].mean(),1),F('odds_full'),F('odds_clip'),F('binary_full'),F('binary_clip'),*K('top_repair','first_repair','second_repair')])
    Tcut.append([model,*nll(*surgery)])
    Twhole.append([model,*[mean_sd(1000*(v[x]-v[y])) for x,y in [('clip','full'),('clip','repair'),('shift','repair'),('only','full'),('clip','first'),('next','front')]]])
    Tfixed.append([model,*nll(*fixed),mean_sd(1000*(v['contract']-v['inside'])),mean_sd(1000*(v['inside']-v['uniform']))])
    Tgrid.append([model,*[F('mse_'+k,4) for k in fixed],*K(*fixed)])
    Q[tag]=a;N[tag]=v
    print(model,tab1[-1],tab2[-1],Tfixed[-1])
for x,y in comp:holm([t for t in tests if (t['first'],t['second'])==(x,y)])
for k0,j in [('boundary30',tab1),('impact30',tab2),('base30',Tbase),('probe30',Tprobe),('binary30',Tbin),('repair30',Tcut),('position30',Twhole),('fixed30',Tfixed),('grid30',Tgrid)]:table(k0,j)
for k0,j in [('paired30',scores),('tests30',tests),('native30',L),('means30',Z)]:write(k0,j)

a=Q['q25'];v=N['q25']
pieces=[]
for y,m,k0 in [(1.55,'Gain','full'),(.57,'Gain+','clip')]:
    pieces.append(r'\massbar{'+str(y)+'}{'+m+'}{'+val(a['binary_'+k0],2)+'}{'+val(a['kl_'+k0],2)+'}')
for y,m,k0,c in [(2.24,'Gain','full','ink'),(1.62,'Gain+','clip','rust'),(1.,'Extrema','repair','jade'),(.38,'Shifted','shift','rust')]:
    pieces.append(r'\lossdot{'+str(y)+'}{'+m+'}{'+val(v[k0],4)+'}{'+c+'}')
(out/'bars30.tex').write_text('\n'.join(pieces)+'\n',encoding='utf8')
t=rows('q25_clock30')
clock=[];tim=[]
for meth,pretty in [('all','Pre-bias'),('mse_32','Rank'),('jfree_0','Read'),('best_0','Gain'),('fit_0','Gain+'),('uniform','Full'),('contract','Both'),('inside','Inner'),('outside','Outer')]:
    x=series(sub(t,method=meth),9,'microseconds','repetition')
    clock.append(dict(method=meth,mean_us=x.mean(),sd_us=x.std(ddof=1)))
    tim.append([pretty,val(x,1),val(x.std(ddof=1),1)])
table('clock30',tim);write('timing30',clock)
if '--pre' in sys.argv:sys.exit()
long_names=['post64','pre64','both64','best_0','fit_0','front','next','jfree_0',*fixed,'req','all','mse_32','def64']
long_desc=['One post','One pre','One K and V','Gain','Gain+','First group','Next group','Read','Full','Both','Inner','Outer','Request','Pre-bias','Rank','D64']
allrecords=[];long=[];tests_long=[];panel=[]
for j,n in enumerate([12,14]):
    raw=rows('q25_long30_'+str(j))+rows('q25_longgrid30_'+str(j))
    ref=prev(29,['prefix29','replication29'][j])
    values={}
    for k in long_names:
        a=sub(raw,method=k)
        if a:
            assert {int(t['labels']) for t in a}=={2047}
            assert all(t['source']==('wiki' if int(t['window'])<[6,10][j] else 'gsm') for t in a)
            values[k]=series(a,n)
            if not j and k in ('best_0','fit_0','jfree_0'):
                assert np.allclose(values[k],series(sub(ref,method=k),n),atol=1.e-6)
        else:values[k]=series(sub(ref,method=k),n)
    panel.append(values)
    for i in range(n):allrecords.append(dict(panel=j,window=i,source='wiki' if i<[6,10][j] else 'gsm',**{k:v[i] for k,v in values.items()}))
lcombined={k:np.concatenate([x[k] for x in panel]) for k in long_names}
for k,title in zip(long_names,long_desc):
    diff=1000*(lcombined[k]-lcombined['all'])
    long.append([title,*[val(x[k]) for x in panel],val(lcombined[k]),mean_sd(diff),int(sum(diff<0))])
for x,y in [('fit_0','best_0'),('fit_0','front'),('next','front'),('contract','inside'),('inside','uniform'),('jfree_0','all'),('jfree_0','def64'),('jfree_0','mse_32'),('post64','all'),('pre64','all')]:
    for j,x0 in enumerate(panel+[lcombined]):tests_long.append(dict(panel=j,first=x,second=y,**stats(1000*(x0[x]-x0[y]))))
for j in range(3):holm([t for t in tests_long if t['panel']==j])
write('continuations30',allrecords);table('long30',long);write('long_tests30',tests_long)
if '--short' in sys.argv:sys.exit()
# Match each short question and each of the 192 stream records by ID.
def order(x):return sorted(x,key=lambda t:(int(t['item']),int(t['seg'])))
def opts(x):return sorted(x,key=lambda t:int(t['item']))
def pool(x):return x.reshape(64,3).sum(1)
gold=opts(sub(read(root/'measure29/q25_read2921_pro10.csv'),method='jfree_0'))
control=order(sub(read(root/'measure29/q25_read2921_stream.csv'),method='jfree_0'))
ind=rows('q25_task3021_pro10');seq=rows('q25_task3021_stream')
qa=[];streams=[];iso=[];qtests=[];task={}
for name,cap in [('post64','One post'),('uniform','Full'),('inside','Inner'),('contract','Both'),('all','Pre-bias'),('jfree_0','Read'),('req','Request'),('mse_32','Rank'),('def64','D64')]:
    if sub(ind,method=name):
        x=opts(sub(ind,method=name));s=order(sub(seq,method=name))
        assert len(x)==1120 and len(s)==192
        assert [(t['item'],t['source'],t['length'],t['answer']) for t in x]==[(t['item'],t['source'],t['length'],t['answer']) for t in gold]
        assert [(t['item'],t['seg'],t['ids'],t['labels']) for t in s]==[(t['item'],t['seg'],t['ids'],t['labels']) for t in control]
        logits=np.array([[float(z[k]) for k in 'ABCDEFGHIJ'] for z in x])
        label=col(x,'answer').astype(int)
        hit=col(x,'match')
        assert np.array_equal(logits.argmax(1)==label,hit)
        assert np.allclose(col(x,'loss'),np.logaddexp.reduce(logits,axis=-1)-logits[np.arange(len(x)),label],atol=1.e-7)
        nll=pool(col(s,'labels')*col(s,'loss'))/6080
        assert (pool(col(s,'labels'))==6080).all() and col(s,'questions').sum()==1960
        correct=pool(col(s,'match'))
    else:
        x=opts(sub(prev(29,'isolated29'),method=name));hit=col(x,'hit')
        assert [t['item'] for t in x]==[t['item'] for t in gold]
        t=sub(prev(29,'stream29'),method=name)
        nll=series(t,64,'nll','stream');correct=series(t,64,'hits','stream')
    task[name]=nll,hit,correct
    qa.append([cap,val(nll),int(correct.sum()),int(hit.sum())])
    streams.extend(dict(method=name,stream=i,nll=n,correct=int(c)) for i,(n,c) in enumerate(zip(nll,correct)))
    iso.extend(dict(method=name,item=t['item'],hit=int(h)) for t,h in zip(x,hit))
for idx,k in enumerate(['stream_nll_milli','isolated_hit','stream_count']):
    for x,y in [('contract','inside'),('contract','uniform'),('inside','uniform'),('post64','uniform'),('inside','all'),('inside','def64'),('inside','mse_32')]:
        qtests.append(dict(metric=k,first=x,second=y,**stats((task[x][idx]-task[y][idx])*(1000 if idx==0 else 1))))
    holm([t for t in qtests if t['metric']==k])
table('task30',qa);write('streams30',streams);write('answers30',iso);write('task_tests30',qtests)

prec=[];detail=[];ptest=[]
for tag in ['q25','mis','ll']:
    obs=rows(tag+'_prec3021_text')
    for n in (64,32):
        v={key:score(obs,key+str(n)) for key in ['uniform','contract','inside']}
        for j in range(12):detail.append(dict(model=names[tag],width=n,window=j,**{k:x[j] for k,x in v.items()}))
        prec.append([names[tag],n,20 if n==64 else 24,*[val(x) for x in v.values()],mean_sd(1000*(v['contract']-v['inside'])),mean_sd(1000*(v['inside']-v['uniform']))])
        for m in ('contract','uniform'):ptest.append(dict(model=names[tag],width=n,first=m,second='inside',**stats(1000*(v[m]-v['inside']))))
for m in ('contract','uniform'):holm([x for x in ptest if x['first']==m])
table('precision30',prec);write('precision30',detail);write('precision_tests30',ptest)
