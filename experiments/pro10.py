"""Paired, zero-shot, ten-option cache experiment on a fixed MMLU-Pro subset.
The benchmark must be obtained separately. No examples or prompt text are released.
"""
import hashlib, string, sys, os, math, csv, fcntl
from collections import defaultdict
from types import SimpleNamespace
from pathlib import Path
import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer
import kv8 as k
import split8 as s
from mp_short import inst,enc
D=Path(__file__).resolve().parent
HASH='0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8'
COUNT=80
def rows():
    path=D/'mmlu10.parquet'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==HASH
    return pq.read_table(path,columns=['category','question_id','question','options','answer','answer_index']).to_pylist()
def prompt(m,r):
    q='Choose the correct option. Output only its letter.\n'+r['question'].strip()+'\n'+'\n'.join(f'{c}. {o}' for c,o in zip(string.ascii_uppercase,r['options']))
    return inst(m,q)
def order(j):return hashlib.sha256(('kv-range-10/'+str(j)).encode()).hexdigest()
def selectfiles(paths):
    pool=defaultdict(list)
    seen=set()
    mm=[SimpleNamespace(tok=Tokenizer.from_file(str(Path(p)/'tokenizer.json')),hybrid=(a<2)) for a,p in enumerate(paths)]
    assert len(mm)==3
    for i,r in enumerate(rows()):
        j=int(r['question_id'])
        assert j not in seen
        seen.add(j)
        if len(r['options'])!=10 or not all((o or '').strip() for o in r['options']):continue
        sizes=[len(prompt(m,r)) for m in mm]
        if min(sizes)<=64 or max(sizes)>512:continue
        pool[r['category']].append(dict(row=i,item=j,subject=r['category'],q2=sizes[0],q9=sizes[1],mis=sizes[2]))
    chosen=[]
    for subject,values in sorted(pool.items()):
        print(subject,len(values),flush=True)
        assert len(values)>=COUNT
        chosen+=sorted(values,key=lambda r:order(r['item']))[:COUNT]
    assert len(chosen)==14*COUNT
    k.record(D/'pro10_sample.csv',chosen)
    print('selected',len(chosen),[sum(r[key] for r in chosen) for key in ['q2','q9','mis']])
def batch(m,ds):
    sample=k.load(D/'pro10_sample.csv');full=rows()
    opts=[enc(m.tok,a) for a in 'ABCDEFGHIJ']
    assert all(len(t)==1 for t in opts) and len(set(t[0] for t in opts))==10
    opts=[x[0] for x in opts]
    z=[]
    for req in sample:
        r=full[int(req['row'])]
        ids=prompt(m,r);j=int(req['item'])
        assert r['question_id']==j and len(ids)==int(req[name]) and len(ids)>64
        target=int(r['answer_index'])
        assert string.ascii_uppercase[target]==r['answer']
        z.append((ids,(req['subject'],j,target,opts,len(ids))))
    z.sort(key=lambda pair:len(pair[0]))
    groups=[]
    for a in range(0,len(z),10):
        block=z[a:a+10];L=len(block[-1][0])
        groups.append((torch.tensor([t+[0]*(L-len(t)) for t,_ in block]),[r for _,r in block]))
    return groups
def score(m,ds,groups,states,label):
    head=m.head();norm=k.weights(m)
    for (_,meta),blk in zip(groups,states):
        batch=torch.stack([z[rec[4]-1] for z,rec in zip(blk,meta)]).cuda()
        logits=k.final_logits(batch,m,norm,head).cpu().double()
        for z,(subject,j,target,opts,n) in zip(logits,meta):
            w=z[opts];w=w-w.max()
            lp=w.log_softmax(0)
            pick=w.argmax().item()
            yield dict(source=subject,item=j,method=label,length=n,answer=target,pick=pick,match=int(pick==target),loss=-lp[target].item(),**{c:float(u) for c,u in zip('ABCDEFGHIJ',w)})
def var(label):
    return s.spec(label) if label.endswith('_split') else s.original(label)
def rec(x,b,t,c,rule):
    return s.recon(x,b,t,c,rule) if isinstance(rule,str) else orig(x,b,t,c,rule)
if __name__=='__main__':
    if sys.argv[1]=='sample':selectfiles(sys.argv[2:]);sys.exit()
    name,path=sys.argv[1].split('=',1)
    assert name in ['q2','q9','mis']
    orig=k.deq;k.deq=rec;k.variant=var;k.select=batch;k.score=score
    labels=['ref']+[a+'2_'+b for a in ('kivi','rot','flex') for b in ['raw','split']]
    with (D/(name+'_kv8_pro10.lock')).open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        k.run(name,path,'pro10',labels)
