"""Frozen maps. 0:8 are rounded refits. Index 9 is split and recode."""
import csv
from collections import defaultdict,Counter
def read(f):
    with open(f,newline='') as z:return list(csv.DictReader(z))
def train(r,s):
    d,i=r['domain'],int(r['segment'])
    if s.startswith('mix'):return d in ['wiki','story'] and i<int(s[3:])//2
    return d=='wiki' and i<int(s)
def pool(rows,keep):
    t=defaultdict(lambda:defaultdict(Counter))
    for r in rows:
        if not keep(r):continue
        a=t[int(r['layer']),int(r['head']),r['side']][r['axis']]
        for f in 'md':
            for j in range(10):a[f+str(j)]+=float(r[f+str(j)])
    return t
def getplans(rows):
    A={}
    for ds in ['1','4','16','mix4','mix16']:
        t=pool(rows,lambda r:train(r,ds))
        for met,key,choices in [('d','fit',range(10)),('m','mse',range(10)),('d','end',(0,8,9))]:
            A[key+ds]={h:min((t[h][ax][met+str(a)],ax+str(a)) for ax in t[h] for a in choices)[1] for h in t}
        if ds!='16':continue
        f=A['fit16'];m=A['mse16']
        for s in 'kv':
            A[s+'only']={h:f[h] if h[2]==s else m[h] for h in f}
        A['split']={h:min((v['d9'],a+'9') for a,v in t[h].items())[1] for h in t}
        A['fixed']={h:min((v['d'+str(j)],a+str(j)) for a,v in t[h].items() for j in range(9))[1] for h in t}
        for j,key in [(0,'one'),(9,'two')]:
            A[key]={h:('t' if h[2]=='k' else 'f')+str(j) for h in t}
        for name in ['gain','rank']:
            plan={}
            for s in 'kv':
                for ax in 'ftr':
                    group=sorted([h for h in t if h[2]==s and f[h][0]==ax])
                    n=sum(f[h][1]=='9' for h in group)
                    alt={h:min((t[h][ax]['m'+str(j)],j) for j in range(9)) for h in group}
                    order=sorted(group,key=lambda h:t[h][ax]['m9']-alt[h][0] if name=='gain' else -t[h][ax]['m0'])
                    for i,h in enumerate(order):plan[h]=ax+str(9 if i<n else alt[h][1])
            A[name]=plan
    return A
