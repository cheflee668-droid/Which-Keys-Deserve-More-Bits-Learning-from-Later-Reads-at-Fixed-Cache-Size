"""Build the opening figure and combined main tables. Run after verify.py."""
from pathlib import Path
import csv,math,sys
from collections import defaultdict
root=Path(__file__).resolve().parent
if len(sys.argv)>=4:
    previous,stage,out=map(Path,sys.argv[1:4])
else:
    previous,stage,out=root/'added',root/'generated25',root/'generated26'
out.mkdir(exist_ok=True,parents=True)
def write(name,values):
    (out/(name+'.tex')).write_text('\n'.join(values)+'\n',encoding='utf-8')
def tex(name):
    return [[x.strip() for x in line.rstrip('\\').split('&')] for line in (stage/(name+'.tex')).read_text().splitlines() if line.strip()]
def row(*values):return ' & '.join(str(v) for v in values)+r'\\'
def numeric(x):
    return x
D=defaultdict(list)
with (previous/'q25_center24.csv').open(encoding='utf-8-sig',newline='') as f:
    for x in csv.DictReader(f):
        if x['source']!='wiki':
            D[int(x['layer'])+1,int(x['head'])+1].append(x)
assert len(D)==112 and all(len(recs)==12 for recs in D.values())
heads={k:[math.fsum(float(r[t]) for r in v)*1000/(12*62*7) for t in ('long16','base','center','short16')] for k,v in D.items()}
assert [sum(g[j]<g[0] for g in heads.values()) for j in (1,2,3)]==[105,111,112]
assert max(heads,key=lambda k:heads[k][1]/heads[k][0])==(28,2)
assert [round(math.fsum(t[j] for t in heads.values())/112,2) for j in range(4)]==[117.92,108.56,83.08,79.54]
print('Hottest head',heads[28,2],'ratio',heads[28,2][1]/heads[28,2][0])
def yy(v):return math.log10(v/6)*1.12
lines=[]
for h in sorted(heads):
    a,b,c,_=heads[h]
    if h==(28,2):continue
    lines.append(r'\draw[trace] '+f'(1.12,{yy(a):.4f})--(2.87,{yy(b):.4f})--(4.62,{yy(c):.4f});')
write('traces26',lines)
bal=tex('balanced25')
dec=tex('rule25')
parts=tex('decomp25')
assert len(bal)==len(dec)==7 and len(parts)==3
coords=[]
main=[]
for n,(e,d) in enumerate(zip(bal,dec)):
    assert e[0]==d[0] and (float(d[2])>0)==(d[4]=='Mean')
    if n<3:
        assert e[0]==parts[n][0]
        share=float(parts[n][-1])
        coords.append(r'\overviewrow{'+str(2.49-n*.97)+'}{'+e[0]+'}{'+f'{share:.1f}'+'}{'+f'{float(e[2]):.3f}'+'}{'+f'{float(e[3]):.3f}'+'}')
    if n==3:main.append(r'\midrule')
    main.append(row(e[0],d[1],d[2],d[3],d[5],d[6],*[numeric(v) for v in e[2:]]))
write('overviewrows26',coords)
write('models26',main)
babi={s[0]:s[1:] for s in tex('babiside25')}
trans={s[0]:s[1:] for s in tex('transfer25')}
assert set(trans)==set(babi) and len(trans)==8
joined=[]
for k in ['BF16','MSE','Fit','D64','Raw','Mean','Bias','Pre-bias']:
    if k in ('MSE','Raw'):joined.append(r'\midrule')
    t=trans[k];b=babi[k]
    assert int(b[0])+int(b[1])==int(b[2]) and int(b[5])+int(b[6])==int(b[7])
    values=t+[b[2],b[7]]
    def bold(x):return r'\textbf{'+x+'}'
    for j in [0,3,4,7,8]:
        sel=[float((trans[z]+[babi[z][2],babi[z][7]])[j]) for z in trans if z!='BF16']
        if k!='BF16' and float(values[j])==(min(sel) if j==0 else max(sel)):values[j]=bold(values[j])
    joined.append(row(k,*values))
write('tasks26',joined)
fix=[]
for z in tex('fixed25'):
    b=next(x for x in bal if z[0]==x[0])
    assert z[1]==b[1] and z[-1]==b[5]
    options=z[2:]+[b[7]]
    best=min(float(q) for q in options if q!='--')
    fix.append(row(z[0],z[1],*[r'\textbf{'+x+'}' if x!='--' and float(x)==best else x for x in options]))
write('bench26',fix)

# Join native attention interference and shift information on the same heads.
joined=[]
for t,v in zip(tex('key25'),parts):
    assert t[0]==v[0]
    assert abs(float(t[4])-float(v[1])-float(v[4]))<0.02
    assert abs(float(t[6])-float(v[2])-float(v[5]))<0.02
    joined.append(row(*t,*v[1:4],v[-1]))
write('bias26',joined)
# Conditional answer analysis, separately from ordinary NLL over all stream tokens.
fresh=Path(sys.argv[4]) if len(sys.argv)>4 else root/'fresh'
def load(tag,task,method):
    with (fresh/('q25_'+tag+'2521_'+task+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        return [v for v in csv.DictReader(f) if v['method']==method]
def answers(tag,m):
    t=load(tag,'pro10',m)
    assert len(t)==len({x['item'] for x in t})==1120
    for v in t:
        q=[float(v[k]) for k in 'ABCDEFGHIJ']
        assert int(v['match'])==(q.index(max(q))==int(v['answer']))
        assert abs(math.log(math.fsum(math.exp(z) for z in q))-q[int(v['answer'])]-float(v['loss']))<1.e-6
    return {v['item']:v for v in t}
a,b=answers('compare','preB'),answers('books','def64')
assert a.keys()==b.keys() and all(a[j]['answer']==b[j]['answer'] and a[j]['source']==b[j]['source'] and a[j]['length']==b[j]['length'] for j in a)
cases=[]
for i,j in [(1,1),(1,0),(0,1),(0,0)]:
    keys=[k for k in a if int(a[k]['match'])==i and int(b[k]['match'])==j]
    x,y=[math.fsum(float(z[k]['loss']) for k in keys) for z in [a,b]]
    cases.append([i,j,len(keys),x/len(keys),y/len(keys),(y-x)/1120])
assert [x[2] for x in cases]==[365,85,102,568]
assert round(sum(t[-1] for t in cases),3)==.487 and round(cases[-1][-1],3)==.486
print('Isolated changes',cases)
with (out/'answer_partition26.csv').open('w',newline='') as f:
    dst=csv.writer(f)
    dst.writerow(['pre_bias_correct','d64_correct','n','pre_bias_nll','d64_nll','contribution_nats_per_prompt'])
    dst.writerows(cases)
import statistics
u=load('compare','stream','preB')
v=load('books','stream','def64')
def streams(rr):
    assert len(rr)==192
    seq=[]
    for i in range(64):
        z=[r for r in rr if int(r['item'])==i]
        assert set(int(r['seg']) for r in z)=={0,1,2}
        seq.append(math.fsum(float(r['option_sum']) for r in z)/sum(int(r['questions']) for r in z))
    return seq
assert {(x['item'],x['seg'],x['ids']) for x in u}=={(x['item'],x['seg'],x['ids']) for x in v}
us,vs=streams(u),streams(v)
df=[q-p for p,q in zip(us,vs)]
print('Option NLL',statistics.mean(us),statistics.mean(vs),statistics.mean(df),statistics.stdev(df),sum(z>0 for z in df))
with (out/'option_streams26.csv').open('w',newline='') as f:
    dst=csv.writer(f)
    dst.writerow(['stream','pre_bias_nll','d64_nll','saving_nats_per_answer'])
    for i in range(len(df)):dst.writerow([i,us[i],vs[i],df[i]])
