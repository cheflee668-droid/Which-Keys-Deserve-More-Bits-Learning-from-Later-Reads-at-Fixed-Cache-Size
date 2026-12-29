"""Rebuild the location diagnostics, matched baselines and follow-up task tables on CPU."""
import sys,hashlib,csv,math,random
from pathlib import Path
from collections import defaultdict
import numpy as np
root,old,original,earlier,out=map(Path,sys.argv[1:6])
partial='--partial' in sys.argv
out.mkdir(exist_ok=True,parents=True)
def read(path):
    if partial and not path.is_file():return []
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def dump(file,rows):
    if not rows:return
    with (out/(file+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def tex(file,rows):
    if rows:(out/(file+'.tex')).write_text(''.join(' & '.join(map(str,row))+'\\\\\n' for row in rows),encoding='utf8')
def group(data,key):
    r=defaultdict(list)
    for x in data:r[x[key]].append(x)
    return r
def total(data,key):return math.fsum(float(r[key]) for r in data)
def d(x,n=2):return f'{x:.{n}f}'
def sd(x,n=2,show=True):
    if len(x)<2:return '--'
    return '$'+('+' if show and np.mean(x)>=0 else '')+d(np.mean(x),n)+r'\pm'+d(np.std(x,ddof=1),n)+'$'
def score(x):
    w=int(sum(x>0));l=int(sum(x<0));n=w+l
    return w,min(1.,math.ldexp(float(sum(math.comb(n,j) for j in range(min(w,l)+1))),1-n)) if n else 1.
def holm(p):
    order=np.argsort(p);best=0;z=np.zeros(len(p))
    for j,i in enumerate(order):
        best=min(1.,max(best,p[i]*(len(p)-j)));z[i]=best
    return z
names={'mini':'Qwen2.5-1.5B','old':'Qwen2-7B','q25':'Qwen2.5-7B','mis':'Mistral-7B','ll':'Llama 3-8B','q38':'Qwen3-8B','q14':'Qwen3-14B'}
biased=['mini','old','q25']
prior=read(old/'short24.csv')
def load_old(tag):
    return {k:np.array([float(v['nll']) for v in sorted(rows,key=lambda w:int(w['window']))]) for k,rows in group([t for t in prior if t['model']==names[tag]],'method').items()}
local=[];desc=[];short=[];src=[];tests=[];pool=[];effects=[];mt=[];mo=[];oracle=[];native=[];stats=[];main=[];fixed=[];basis=[];choice=[];moments=[];delta=[];new={}
T0={}
for tag,name in names.items():
    V=load_old(tag)
    for key,alias in [('BF16','ref'),('tr','raw'),('hom','mu'),('center','adaptive')]:
        if key in V:V[alias]=V[key]
    if tag!='q14':
        records=read(root/(tag+'_compare2521_text.csv'))
        for mode,obs in group(records,'method').items():
            assert len(obs)==24 and all(int(t['labels'])==1983 for t in obs)
            x={(int(t['item']),int(t['seg'])):float(t['loss']) for t in obs}
            assert all(t['source']==('test' if int(t['item'])<6 else 'worked') for t in obs)
            V[mode if mode!='center' else 'mu']=np.array([.5*(x[i,0]+x[i,1]) for i in range(12)])
        data=read(root/(tag+'_mechanism25.csv'))
        if not data and partial:continue
        n={'mini':56,'old':112,'q25':112,'ll':256,'mis':256,'q38':288}[tag]
        assert len(data)==28*n and len({(int(x['seg']),x['layer'],x['head']) for x in data})==28*n
        assert all(float(x['q_bias'])==float(x['v_bias'])==int(x['hasbias'])==(tag in biased) for x in data)
        calibration=[x for x in data if x['source']=='wiki']
        held=[x for x in data if x['source']!='wiki']
        assert len(calibration)==16*n and len(held)==12*n
        def per(z,c):return total(z,c)*1000/total(z,'rows')
        D={key:per(held,key) for key in held[0] if key.startswith(('D','M'))}
        T0[tag]=D
        def percent(z):return 100*(1-total(z,'Dcenter')/total(z,'Draw'))
        cal,ret=map(percent,[calibration,held])
        def val(k):return d(D[k]) if k in D else '--'
        mt.append([name,*[val('D'+j) for j in ['raw','step','cstep','int','mx','center','pre','preC','rot']]])
        means=[x for x in calibration if x['seg']=='0']
        mx=max(float(x['bmax']) for x in means)
        fit=100*(1-total(means,'rest')/total(means,'norm'))
        energy=100*total(means,'postbias')/total(means,'biasnorm') if tag in biased else 0.
        share=100*(D['Mraw']-D['Mcenter'])/(D['Draw']-D['Dcenter'])
        print('source',tag,d(mx),d(fit),d(energy),'KL',*[val('D'+m) for m in ['raw','center','bias','other','preB']],d(cal),d(ret),'mass',d(share))
        before,after=D['Draw'],D['Dcenter']
        choice.append([name,'Yes' if tag in biased else 'No',d(cal),d(ret),'Mean' if cal>0 else 'Raw'])
        if tag in biased:
            desc.append([name,d(mx,0),d(fit),d(energy),val('Draw'),val('Dother'),val('Dcenter'),val('Dbias'),val('DpreB')])
            basis.append([name,*[val(key) for key in ['Mraw','Mcenter','Mbias']],d(before-D['Mraw']),d(after-D['Mcenter']),d(D['Dbias']-D['Mbias']),d(share,1)])
        for i,u in group(held,'seg').items():
            for met,z in D.items():
                if not met.startswith('D'):continue
                M=per(u,'M'+met[1:]);v=per(u,met)
                native.append(dict(model=name,window=int(i)-16,mode=met[1:],kl=v,across=M,within=v-M))
        if tag in ('mini','q25'):
            raw=read(root/(tag+'_rotary25.csv'))
            assert len(raw)==12*n
            for label,z in [(name,raw)]+([('L28 H2',[x for x in raw if (x['layer'],x['head'])==('27','1')])] if tag=='q25' else []):
                if label==name:assert abs(per(z,'Draw')-D['Draw'])<.01
                direct=[]
                for key in ['raw','mid','width','both','assign']:
                    u,v,w=[per(z,m+key) for m in ['D','M32','M64']]
                    oracle.append(dict(scope=label,policy=key,kl=u,across32=v,across64=w,within32=u-v,within64=u-w))
                    direct.append(d(u))
                mo.append([label,*direct])
            print('oracle',mo[-1])
        if tag in ('mis','q25','ll'):
            baseread=read(earlier/(tag+'_center24.csv'))
            chk=[v for v in baseread if v['source']!='wiki']
            assert abs(total(chk,'base')*1.e3/total(held,'rows')-before)<.005
            assert abs(total(chk,'center')*1.e3/total(held,'rows')-after)<.005
    else:
        raw=read(earlier/'q14_center24.csv')
        cal=100*(1-total([z for z in raw if z['source']=='wiki'],'center')/total([z for z in raw if z['source']=='wiki'],'base'))
        ret=100*(1-total([z for z in raw if z['source']!='wiki'],'center')/total([z for z in raw if z['source']!='wiki'],'base'))
        choice.append([name,'No',d(cal),d(ret),'Mean' if cal>0 else 'Raw'])
    def mean(k):return d(V[k].mean(),5) if k in V else '--'
    if not partial:
        assert {'ref','raw','mu','pre'}<=V.keys()
        if tag!='q14':assert {'step','cstep','mx','int','preC'}<=V.keys()
        if tag in biased:assert {'bias','preB','other','cstep','mx','int'}<=V.keys()
    def pair(k,l):
        if not all(s in V for s in [k,l]):return '--'
        return sd((V[k]-V[l])*1000)
    for key,values in V.items():
        assert len(values)==12 and np.isfinite(values).all()
        short.extend(dict(model=name,window=i,source=('WikiText' if i<6 else 'GSM8K'),write=key,nll=v) for i,v in enumerate(values))
    main.append([name,*[mean(k) for k in ['ref','raw','mu','bias','pre','preC','preB']]])
    if 'raw' in V and 'mu' in V:
        sav=1000*(V['raw']-V['mu'])
        w,p=score(sav)
        choice[-1]+=[sd(sav),w]
        print('effects',name,main[-1],choice[-1])
    else:choice[-1]+=['--','--']
    if tag in biased:effects.append([name,pair('raw','bias'),pair('pre','preB'),pair('mu','bias'),pair('preC','preB')])
    if tag in ('mis','ll','q25','q14'):fixed.append([name,*[mean(k) for k in ['ref','MSE','Fit','adaptive','D16','D32','D64','pre']]])
    if tag!='q14':local.append([name,*[mean(k) for k in ['raw','step','cstep','int','mx','mu','preC','bias']]])
    new[tag]=V
    if tag=='q25':
        for policy,display in [('adaptive','Center'),('preB','Pre-bias')]:
            for base in ['Fit','MSE','D64']:
                diff=(V[base]-V[policy])*1000;w,p=score(diff)
                tests.append([display,base,d(V[policy].mean(),5),sd(diff),w,d(p,4)])
                stats.append(dict(proposed=display,reference=base,mean=diff.mean(),sd=diff.std(ddof=1),wins=w,p=p))
        print('paired',tests)
for t,x,ap in zip(tests,stats,holm([u['p'] for u in stats])):
    t.append(d(ap,4));x['holm']=ap
for fn,table in [('balanced25',main),('key25',desc),('rule25',choice),('oracle25',mo),('layout25',local),('local25',mt),('tests25',tests),('fixed25',fixed),('changes25',effects),('decomp25',basis)]:tex(fn,table)
for fn,z in [('loss25',short),('paired25',stats),('profiles25',native),('repairs25',oracle)]:dump(fn,z)

# Follow-up task predictions
methods={'ref':'BF16','mse16':'MSE','fit16':'Fit','tr':'Raw','hom':'Mean','bias':'Bias','preB':'Pre-bias','def64':'D64'}
legacy=[t for t in read(old/'stream24.csv') if t['model']==names['q25']]
streams=group(legacy,'method')
index={(r['item'],r['seg']):r for r in read(earlier/'q25_rawtr2421_stream.csv')}
for method,seq in group(read(root/'q25_compare2521_stream.csv')+read(root/'q25_books2521_stream.csv'),'method').items():
    assert len(seq)==192 and all(index[x['item'],x['seg']]['ids']==x['ids'] for x in seq)
    for i,s in group(seq,'item').items():
        assert len(s)==3 and total(s,'labels')==6080
        loss=sum(float(x['loss'])*int(x['labels']) for x in s)/6080
        streams[method].append(dict(model=names['q25'],method=method,stream=i,nll=loss,answers=int(total(s,'match')),total=int(total(s,'questions'))))
qa=group(read(earlier/'q25_native2421_pro10.csv')+read(earlier/'q25_origin2421_pro10.csv')+read(original/'q25_answers21_pro10.csv')+read(root/'q25_compare2521_pro10.csv')+read(root/'q25_books2521_pro10.csv'),'method')
def ordered(k):return np.array([float(t['nll']) for t in sorted(streams[k],key=lambda a:int(a['stream']))])
ref={r['item']:r for r in qa['ref']}
oldqa={r['item']:r for r in qa['mse16']}
st=[];sv=[];qq=[]
for k,label in methods.items():
    if partial and (not streams[k] or not qa[k]):continue
    assert len(qa[k])==1120 and {r['item'] for r in qa[k]}==set(ref)
    assert len(streams[k])==64 and total(streams[k],'total')==1960
    assert {int(x['stream']) for x in streams[k]}==set(range(64))
    a=ordered(k);mse=1000*(ordered('mse16')-a)
    raw=1000*(ordered('tr')-a)
    for x in qa[k]:
        assert all(x[y]==ref[x['item']][y] for y in ('source','length','answer'))
        assert int(x['pick'])==np.argmax([float(x[c]) for c in 'ABCDEFGHIJ'])
        assert int(x['match'])==(x['answer']==x['pick'])
    changes=[int(x['match'])-int(oldqa[x['item']]['match']) for x in qa[k]]
    w,pv=score(mse)
    st.append([label,d(a.mean(),5),sd(mse) if k!='mse16' else '--',w if k!='mse16' else '--',int(total(streams[k],'answers')),int(total(qa[k],'match')),changes.count(1),changes.count(-1)])
    print('stream',st[-1],sd(raw),score(raw),pv)
    sv+=streams[k]
    qq.append(dict(policy=label,nll=a.mean(),savings=mse.mean(),sd=mse.std(ddof=1),wins=w,signp=pv,vsraw=raw.mean(),rawsd=raw.std(ddof=1),rawwins=int(sum(raw>0)),answers=st[-1][4],isolated=st[-1][5],fix=changes.count(1),lost=changes.count(-1)))
acc=[]
def compare_answers(name,policy,base,diff):
    w,p=score(diff)
    acc.append(dict(task=name,write=methods[policy],reference=methods[base],fix=w,lost=int(sum(diff<0)),unadjusted_p=p))
if not partial:
    for a,b in [('hom','tr'),('preB','def64'),('preB','mse16'),('preB','fit16')]:
        y={t['item']:int(t['match']) for t in qa[b]}
        compare_answers('MMLU-Pro',a,b,np.array([int(t['match'])-y[t['item']] for t in qa[a]]))
sr=[];ps=[];sp=[]
for policy in ['bias','preB']:
    for comp in ['mse16','fit16','def64']:
        if partial and not streams[comp]:continue
        a=1000*(ordered(comp)-ordered(policy))
        wins,prob=score(a)
        ps.append(prob)
        sp.append(dict(write=methods[policy],reference=methods[comp],saving=a.mean(),sd=a.std(ddof=1),wins=w,p=prob))
        sr.append([methods[policy],methods[comp],sd(a),wins,f'{prob:.3g}'])
for rr,cor in zip(sr,holm(ps)):
    rr.append(f'{cor:.3g}')
    print('stream contrast',rr)
    for ind in (4,5):
        if 'e' in rr[ind]:
            xx,yy=rr[ind].split('e');rr[ind]='$'+xx+r'\times10^{'+str(int(yy))+'}$'
for x,y in zip(sp,holm(ps)):x['holm']=y
dump('streamtests25',sp)
tex('streamtest25',sr)
tex('transfer25',st);dump('streams25',sv);dump('task25',qq)
if not partial:
    # Descriptive check. The MMLU and text tasks differ in content, context resets and target counts.
    paired=[]
    def collect(scope,unit,left,right):
        paired.append(dict(scope=scope,unit=unit,Pre_bias=left,D64=right,saved_mnat=1000*(right-left)))
    for domain in ['WikiText','GSM8K']:
        s0={(x['write'],x['window']):x['nll'] for x in short if x['source']==domain and x['model']==names['q25']}
        for u in sorted({t[1] for t in s0}):collect(domain,u,s0['preB',u],s0['D64',u])
    a={(int(v['item']),int(v['seg'])):v for v in read(root/'q25_compare2521_stream.csv') if v['method']=='preB'}
    b={(int(v['item']),int(v['seg'])):v for v in read(root/'q25_books2521_stream.csv') if v['method']=='def64'}
    assert set(a)==set(b) and len(a)==192
    for i,j in sorted(a):
        assert int(a[i,j]['labels'])==int(b[i,j]['labels'])==[1984,2048,2048][j]
        collect(['queries64-2047','queries2048-4095','queries4096-6143'][j],i,float(a[i,j]['loss']),float(b[i,j]['loss']))
    for s0,z in group(paired,'scope').items():
        print('interval',s0,sd([c['saved_mnat'] for c in z]))
    dump('intervals25',paired)

# All 8K and 16K observations use a seeded index set common to all policies.
task=[];rawb=[];signs=[];sizes=[]
for a,n in [(8,32),(16,16)]:
    ks=list(methods)
    base={}
    for k in ks:
        z=read(root/f'q25_babi25_{a}_{k}.csv')
        if partial and not z:continue
        assert len(z)==2*n
        sections=group(z,'task')
        for u in (2,3):
            order=list(range(100));random.Random(2525+u).shuffle(order)
            assert [int(x['item']) for x in sections[str(u)]]==order[:n]
        for row in z:
            item=(row['task'],row['item'])
            assert row['method']==k
            opts=[float(row[r]) for r in ['bathroom','bedroom','garden','hallway','kitchen','office']]
            assert int(row['match'])==(np.argmax(opts)==int(row['gold']))
            # Six-way argmax breaks ties by room order. Full vocabulary breaks them by token ID.
            ids=[14852,13829,13551,50802,9780,5163]
            assert int(row['greedy']) in (0,1)
            if int(row['greedy']):
                assert min(ids[i] for i,u in enumerate(opts) if u==max(opts))==ids[int(row['gold'])]
            assert abs(math.log(sum(math.exp(q) for q in opts))-opts[int(row['gold'])]-float(row['loss']))<1e-7
            if item not in base:
                base[item]=row
                sizes.append(int(row['n']))
            assert all(row[c]==base[item][c] for c in ['digest','source','gold','n'])
        rawb+=z
        v=[str(a)+'K',methods[k],*[int(total(s,'match')) for s in [sections['2'],sections['3'],z]],int(total(z,'greedy')),d(total(z,'loss')/len(z),3)]
        task.append(v)
        print('BABI',v)
if not partial:assert len(task)==16 and len(rawb)==768
blocks={}
for u in task:blocks.setdefault(u[1],[]).extend(u[2:])
if not partial:
    assert all(len(l)==10 for l in blocks.values())
    tex('babiside25',[[k,*v] for k,v in blocks.items()])
    for a in ['8','16']:
        flat={k:{(v['task'],v['item']):int(v['match']) for v in rawb if v['length']==a and v['method']==k} for k in methods}
        for k in ['mse16','fit16','def64','hom']:
            diff=np.array([flat['preB'][j]-v for j,v in flat[k].items()])
            compare_answers('BABILong-'+a+'K','preB',k,diff)
            print("correct",a,k,sum(diff>0),sum(diff<0),score(diff))
dump('answertests25',acc)
for b in oracle:
    assert -1e-5<=b['across64']<=b['across32']+1.e-6<=b['kl']+1.e-5
for label,selected in group(oracle,'scope').items():
    a,b=selected[-2:]
    print('recode',label,a['kl']-b['kl'],a['across64']-b['across64'],(a['across32']-b['across32'])-(a['across64']-b['across64']),a['within32']-b['within32'])

print('LENGTH',min(sizes),max(sizes))
tex('babi25',task);dump('retrieval25',rawb)
perf=[]
for b in [1,4]:
    rows=read(root/f'mini_speed25_{b}_8192.csv')
    if partial and not rows:continue
    assert len(rows)==15
    m=group(rows,'method')
    rates=[]
    for key in ['ref','tr','hom']:
        z=sorted(m[key],key=lambda x:int(x['repeat']))
        assert [int(x['repeat']) for x in z]==list(range(5)) and all(abs(float(r['elapsed'])*float(r['throughput'])-64*b)<1.e-5 for r in z)
        rates.append(np.array([float(r['throughput']) for r in z]))
    perf.append([b,*[sd(x,2,False) for x in rates],sd(100*(rates[2]/rates[0]-1),1)])
    print('speed',perf[-1])
tex('speed25',perf)
# Numeric coordinates for the location / width / reassignment figure.
fig=[]
for i,r in enumerate(mo):
    z=[float(x) for x in r[1:]]
    fig.append(r'\expandafter\def\csname surgery'+str(i)+r'\endcsname{'+','.join(map(str,z))+'}')
(out/'surgery25.tex').write_text('\n'.join(fig)+'\n',encoding='utf8')
if not partial:
    assert len(mt)==6 and len(main)==7 and len(desc)==3 and len(sv)==512
    assert all(len(r)==7 for r in choice)
    print('STRICT PASS',len(short),'short records',len(native),'KL records',len(sv),'stream records',len(rawb),'BABILong records')
