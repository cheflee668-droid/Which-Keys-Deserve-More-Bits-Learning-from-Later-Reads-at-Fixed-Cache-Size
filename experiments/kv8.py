"""Causal, equal-storage KV experiments. See KV8.md for exact scope."""
from scalebits import *
from mp_aime import weights,final_logits,matrix
from mp_short import batchset
from byteplan import load
G=64
def affine(x,b,clip=1.,fit=0):
    # Metadata is rounded before testing for an improvement.
    lo,hi=torch.aminmax(x,dim=-1,keepdim=True)
    a=lo*clip
    s=((hi-lo)*clip/(2**b-1)).clamp_min(2**-24)
    c=((x-a)/s).round().clamp(0,2**b-1)
    s=s.half().float();a=a.half().float()
    if fit:
        mx=x.mean(-1,True)
        for step in range(fit):
            cc=c if step==0 else ((x-a)/s).round().clamp(0,2**b-1)
            mc=cc.mean(-1,True)
            h=cc-mc
            var=h.square().sum(-1,True)
            sn=(((x-mx)*h).sum(-1,True)/var.clamp_min(1e-10)).clamp_min(2**-24).half().float()
            sn=torch.where(var>0,sn,s)
            an=(mx-sn*mc).half().float()
            old=(x-(s*c+a)).square().sum(-1,True)
            new=(x-(sn*cc+an)).square().sum(-1,True)
            yes=new<old
            if step:c=torch.where(yes,cc,c)
            a=torch.where(yes,an,a);s=torch.where(yes,sn,s)
    return c,s,a
def groups(x,time):
    return (x.transpose(-1,-2) if time else x).unflatten(-1,(-1,G))
def restore(x,time):
    y=x.flatten(-2)
    return y.transpose(-1,-2) if time else y
def deq(x,b,time,clip,fit):
    c,s,a=affine(groups(x,time),b,clip,fit)
    return restore(c*s+a,time)
def proto(x,r):
    return x@r if r is not None else x
def variant(label):
    base,method=label.split('_')
    b=int(base[-1]);kind=base[:-1]
    assert kind in ('flex','kivi','rot') and b in (2,4)
    fk,fv={'raw':(0,0),'k':(1,0),'v':(0,1),'kv':(1,1),'iter':(3,3)}[method]
    return b,kind=='kivi',.95 if kind=='rot' else 1.,fk,fv
def encode(k,v,label,H):
    b,time,clip,fk,fv=variant(label)
    r=H if clip<1 else None
    # Rotate and unrotate just the compressed prefix, keeping Q and active KV native.
    def recon(x,axis,fit):
        y=deq(proto(x,r),b,axis,clip,fit)
        return y@r.mT if r is not None else y
    return recon(k,time,fk),recon(v,False,fv)
def mask8(t,device):
    j=torch.arange(t,device=device)[None,:];start=(j.T//G)*G
    return torch.cat((j[:,:((t-1)//G)*G]<start,(j>=start)&(j<=j.T)),1)
def attend(q,k,v,label,H,mask):
    n=((k.size(-2)-1)//G)*G
    if n:
        if label=='ref':x,y=k[:,:,:n],v[:,:,:n]
        else:x,y=encode(k[:,:,:n],v[:,:,:n],label,H)
        k=torch.cat((x,k),2);v=torch.cat((y,v),2)
    return F.scaled_dot_product_attention(q.flatten(1,2).bfloat16(),k.bfloat16(),v.bfloat16(),attn_mask=mask,enable_gqa=True).transpose(1,2)
def select(m,ds):
    if ds=='arc':return batchset(m,'arc')
    if ds=='math':return batchset(m,'math')
    assert ds in ['text','hold']
    x,src,_=streams(m,'test' if ds=='text' else 'check')
    return [(torch.stack([seq[a:a+2048] for a in (0,16384)]),[(s,j,0),(s,j,1)]) for j,(seq,s) in enumerate(zip(x,src))]
def score(m,ds,batches,states,label):
    head=m.head();n=weights(m)
    for (ids,meta),blk in zip(batches,states):
        if ds in ('arc','math'):
            batch=torch.cat([z[rec[2]] for z,rec in zip(blk,meta)]).cuda()
            logits=torch.cat([final_logits(x,m,n,head).cpu() for x in batch.split(128)])
            offset=0
            for d,j,ix,target,opts in meta:
                k=len(ix);pred=logits[offset:offset+k];offset+=k
                if opts:pred=pred[:,opts]
                y=torch.tensor(target)
                loss=F.cross_entropy(pred,y,reduction='mean')
                yield dict(source=d,item=j,seg=0,method=label,length=ix[0]+1,labels=k,loss=float(loss),match=int(torch.equal(pred.argmax(-1),y)),answer=target[0] if opts else -1,pick=int(pred[0].argmax()) if opts else -1)
        else:
            for tok,z,(s,j,seg) in zip(ids,blk,meta):
                tok=tok.cuda()
                loss=torch.zeros((),dtype=torch.float64,device='cuda')
                for first in range(G,len(tok)-1,256):
                    stop=min(first+256,len(tok)-1)
                    pred=final_logits(z[first:stop].cuda(),m,n,head)
                    loss+=F.cross_entropy(pred,tok[first+1:stop+1],reduction='sum')
                    del pred
                assert torch.isfinite(loss)
                yield dict(source=s,item=j,seg=seg,method=label,length=len(tok),labels=len(tok)-1-G,loss=loss.item()/(len(tok)-1-G),match=-1,answer=-1,pick=-1)
def grid8(s):
    if s=='ref' or '_' in s:return [s]
    b,variants=s.split(':')
    return [x+b+'_'+v for v in variants.split('+') for x in ['flex','kivi','rot']]
@torch.inference_mode()
def run(name,path,ds,labels):
    import time
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(float(os.getenv('CAP','.42')))
    mdl=Model(path);H=matrix(mdl)
    assert torch.allclose(H@H.T,torch.eye(mdl.d,device='cuda'),atol=2e-6)
    batches=select(mdl,ds);out=D/(name+'_kv8_'+ds+'.csv')
    rows=load(out) if out.exists() else []
    E=mdl.param(mdl.root+'embed_tokens.weight')
    T=max(x.size(1) for x,_ in batches)
    pos,cs=mdl.position(torch.zeros((1,T,1),device='cuda',dtype=torch.bfloat16))
    masks={x.size(1):mask8(x.size(1),'cuda') for x,_ in batches}
    log('jobs',name,ds,len(batches),T,sum(x.numel() for x,_ in batches))
    for label in labels:
        if any(row['method']==label for row in rows):continue
        t0=time.time()
        states=[E[x].bfloat16() for x,_ in batches]
        for i in range(mdl.cfg.num_hidden_layers):
            l=mdl.layer(i);att=getattr(l,'self_attn',None)
            if att is not None:
                original=att.forward
                def f(hidden_states,position_embeddings,**kwargs):
                    q,k,v,g=components(att,hidden_states,position_embeddings)
                    y=attend(q,k,v,label,H,masks[k.size(2)])
                    if g is not None:y=y*g.sigmoid()
                    return att.o_proj(y.flatten(2)),None
                att.forward=f
            for host in states:
                t=host.size(1)
                host.copy_(l(host.cuda(),position_ids=pos[:,:t],position_embeddings=tuple(x[...,:t,:] for x in cs)))
            if att is not None:att.forward=original;del f,original
            del att,l
            if i==3:log(name,label,i,torch.cuda.max_memory_allocated()//1048576)
        part=list(score(mdl,ds,batches,states,label))
        assert all(math.isfinite(r['loss']) for r in part)
        rows.extend(part);record(out,rows)
        log('saved',name,ds,label,len(part),round(sum(r['loss'] for r in part)/len(part),6),sum(r['match'] for r in part),round(time.time()-t0,1))
    log('DONE',name,ds)
if __name__=='__main__':
    import fcntl
    name,path=sys.argv[1].split('=',1);ds=sys.argv[2]
    labels=sum([grid8(k) for k in sys.argv[3:]],[])
    with (D/(name+'_kv8_'+ds+'.lock')).open('a') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(name,path,ds,labels)
