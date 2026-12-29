"""Paired margin and value tests. One fixed map per layer, KV head and tensor."""
import kv8 as k, split8 as sp, moment8 as mo
from kv8 import torch,F,D,os,sys,math,record,log
from choose18 import plans
k.affine=mo.old;k.variant=mo.original
def writer(x,a,H):
    axis,r=a
    time=axis=='t';clip=.95 if axis=='r' else 1.
    if axis=='r':x=x@H
    if r=='1':
        c,s,b=mo.moment(k.groups(x,time),2,clip,1)
        y=k.restore(c*s+b,time)
    else:y=sp.recon(x,2,time,clip,'split' if r=='2' else 'raw')
    return ((y@H.T) if axis=='r' else y).bfloat16().float()
def loss(A,B,C,w):
    # Allow the old decoded outputs to be interpolated separately at every coordinate.
    # The actual writer can pick one end only, hence this is an optimistic bound.
    common=(A*B>0)
    floor=torch.where(common,torch.minimum(A.abs(),B.abs()),0.)
    reduce=lambda t:(t.square()*w).double().flatten(2).sum(-1)
    return [reduce(x) for x in (A,B,C,floor)]
def klrows(z,p,a,b,v):
    # Log-sum-exp of a score change, centered under the reference distribution.
    base=z.logsumexp(-1)
    du=b-a
    out=[]
    for e in (a,b,v,(a+b)*.5):
        s=z+e
        val=(s.logsumexp(-1)-base-(p*e).sum(-1)).double().flatten(2).sum(-1)
        slope=((s.softmax(-1)-p)*du).double().flatten(2).sum(-1)
        out.extend([val,slope])
    return out
def stats(m,H,q,K,V,i,name,offset):
    b,h,T,d=K.shape
    ids=torch.arange(95,T,32,device=K.device)
    prefix=ids[:,None]//64*64>torch.arange(T,device=K.device)[None]
    causal=ids[:,None]>=torch.arange(T,device=K.device)[None]
    Q=q.index_select(-2,ids)*d**-.5
    z=(Q@K.mT.unsqueeze(2)).masked_fill(~causal,-torch.inf)
    p=z.softmax(-1)
    true,ix=z.topk(2,dim=-1)
    gap=(true[...,0]-true[...,1])
    ok=gap>0
    cen=lambda t:t-t.gather(-1,ix[...,:1])
    margins=lambda t:t.gather(-1,ix[...,1:]).squeeze(-1)
    pooled=lambda t:t.double().flatten(2).sum(-1)
    for side,x in (('k',K),('v',V)):
        for ax in ('ftr' if side=='k' else 'fr'):
            err=[];mse=[]
            for u in '012':
                val=writer(x,ax+u,H)
                dx=val-x
                mse.append(pooled(dx[:,:,:-64].square())/pooled(x[:,:,:-64].square()).clamp_min(1.e-18))
                if side=='k':err.append(cen((Q@dx.mT.unsqueeze(2))*prefix))
                else:err.append((p*prefix)@dx.unsqueeze(2))
            a,c,v=err
            vals=loss(a,c,v,p if side=='k' else 1.)
            if side=='k':
                e,f,g=map(margins,err)
                lower=torch.where(e*f>0,torch.minimum(e.abs(),f.abs()),0.)
                lost=(lower>.25*gap)&ok
                passes=[(t.abs()<=.25*gap)&ok for t in [e,f,g]]
                assert not ((passes[0]|passes[1])&lost).any()
                cnt=[pooled(t) for t in (ok,lost,lost&passes[2],*passes)]
            else:cnt=[torch.zeros_like(mse[0])]*6
            vals=vals+mse+cnt+[pooled(a*c*(p if side=='k' else 1.))]
            vals+=klrows(z,p,a,c,v) if side=='k' else [torch.zeros_like(mse[0])]*8
            a=torch.stack(vals,-1).cpu().tolist()
            columns='risk0 risk1 risk2 floor mse0 mse1 mse2 valid fail saved good0 good1 good2 cross f0 d0 f1 d1 f2 d2 fm dm'.split()
            for r in range(b):
                for j in range(h):
                    yield dict(model=name,layer=i,head=j,kv=side,axis=ax,segment=offset+r,count=1,**dict(zip(columns,a[r][j])))
@torch.inference_mode()
def run(name,path,stage):
    m=k.Model(path);H=k.matrix(m)
    if stage in ('cal','tight','curve'):ids=m.ids('validation',2048,4,12288)
    elif stage in ('audit','future'):ids=torch.cat([m.ids(s,32768,6,0)[:,2048:4096] for s in ('test','worked')])
    else:raise KeyError(stage)
    x=m.param(m.root+'embed_tokens.weight')[ids].bfloat16()
    pos,cs=m.position(x[:1].cuda())
    rows=[]
    for i in range(m.cfg.num_hidden_layers):
        l=m.layer(i);att=getattr(l,'self_attn',None)
        for j,t in enumerate(x.split(1)):
            y=t.cuda()
            if att is not None:
                q,key,val,g=k.components(att,l.input_layernorm(y),cs)
                rows.extend(stats(m,H,q,key,val,i,name,j))
                del q,key,val,g
            t.copy_(l(y,position_ids=pos,position_embeddings=cs))
            del y
        del l,att
        if i%4==3:log('stat',name,stage,i,len(rows),torch.cuda.max_memory_allocated()//1048576)
    record(D/f'{name}_{stage}18.csv',rows)
    if stage=='cal':
        from collections import Counter
        for p,z in plans(rows).items():
            if p.endswith('cert'):log(name,p,Counter(z.values()))
    log('DONE',name,stage)
if __name__=='__main__':
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(float(os.environ['CAP']))
    for s in sys.argv[2:]:run(*sys.argv[1].split('=',1),s)
