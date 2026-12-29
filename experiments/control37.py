"Fixed-rate mechanisms. First 20 questions per MMLU-Pro subject, no answer conditioning."
import trade32 as T,guard32 as W, long29, pro10
from trade32 import *
import shutil
from statistics import NormalDist
def group64(x,temporal):
    y=(x.transpose(-1,-2) if temporal else x).unflatten(-1,(-1,64))
    a,b=y.aminmax(dim=-1,keepdim=True)
    l=a.half().float()
    s=((b-a)/3).half().float()
    r=(l+s*((y-l)/s.clamp_min(1e-20)).round().clamp(0,3)).flatten(-2)
    return r.transpose(-1,-2) if temporal else r
def reserve4(x,y,temporal):
    # 64 BF16 bits, 60 binary labels, two FP16 levels, 4 padding bits.
    # Values have one pair of levels per 64 dimensions for each of 60 tokens.
    v=x[:,:,4:64]
    z=v.transpose(-1,-2) if temporal else v.unflatten(-1,(2,64))
    lo=z<z.mean(-1,True)
    mean=lambda sel:((z*sel).sum(-1,True)/sel.sum(-1,True).clamp_min(1)).half().float()
    w=torch.where(lo,mean(lo),mean(~lo))
    y[:,:,:4]=x[:,:,:4]
    y[:,:,4:64]=w.transpose(-1,-2) if temporal else w.flatten(-2)
    return y
def sparse(P,att,cs):
    # 8192 2-bit labels + 256 E4 endpoint bytes + 81 (13+12)-bit entries + 23 padding bits.
    shift=0. if att.k_proj.bias is None else att.k_proj.bias.view(1,-1,1,128).float()
    u=(P-shift).unflatten(2,(-1,64))
    score=(u-u.mean(-2,True)).abs().flatten(-2)
    idx=score.argsort(dim=-1,descending=True,stable=True)[...,:81]
    mask=torch.zeros_like(score,dtype=torch.bool).scatter_(-1,idx,True).view_as(u)
    l=cast(u.masked_fill(mask,torch.inf).amin(-2,True))
    h=cast(u.masked_fill(mask,-torch.inf).amax(-2,True))
    # Even an entirely excepted channel has a finite (unused) grid.
    l=torch.where(l<=h,l,h)
    mid=(h+l)/2;r=(h-l)/2
    t=NormalDist().inv_cdf(.66)/NormalDist().inv_cdf(.98)
    err=u-mid
    reco=mid+torch.where(err>=0,r,-r)*torch.where(err.abs()>(1+t)*r*.5,1.,t)
    out=torch.where(mask.flatten(2,3),coarsen(P),reco.flatten(2,3)+shift)
    return rotate(out.bfloat16(),tuple(a[:,:P.shape[2]] for a in cs)).float()
def action(x,a,H):
    if not a:return x
    i,side,label=a
    if label in ('AxisBF','FixedBF','Base'):
        y=group64(x,side=='k') if label=='AxisBF' else apply(x,(i,side,'F'),H)
        if label!='Base':y[:,:,:4]=x[:,:,:4]
        return y
    if label in ('Axis','Axis4'):
        y=group64(x,side=='k')
        return y if label=='Axis' else reserve4(x,y,side=='k')
    if label=='Sparse':
        if side=='v':return value(x,'F',H)
        att,X,cs=orig.last
        return sparse(prekeys(att,X)[:,:,:x.shape[2]],att,cs)
    if label=='Pivot4':
        y=apply(x,(i,side,'F'),H)
        return reserve4(x,y,side=='k')
    return T.routed(x,a,H)
def subset(m,tag,ds):
    from collections import Counter
    table=k.load(g.D/'pro10_sample.csv');count=Counter()
    pick=[]
    for x in table:
        if count[x['subject']]<20:pick.append(x)
        count[x['subject']]+=1
    assert len(pick)==280
    default=k.load
    k.load=lambda file:pick if Path(file).name=='pro10_sample.csv' else default(file)
    try:return original(m,tag,ds)
    finally:k.load=default
def score(m,ds,groups,states,label):
    head=m.head();norm=k.weights(m)
    for (_,meta),blk in zip(groups,states):
        batch=torch.stack([z[rec[4]-1] for z,rec in zip(blk,meta)]).cuda()
        logits=k.final_logits(batch,m,norm,head).cpu().double()
        for z,(subject,j,target,opts,n) in zip(logits,meta):
            w=z[opts]; lp=w.log_softmax(0)
            pick=w.argmax().item()
            yield dict(source=subject,item=j,method=label,length=n,answer=target,pick=pick,match=int(pick==target),loss=-lp[target].item(),greedy=int(z.argmax()),exact=int(z.argmax()==opts[target]))
if __name__=='__main__':
    tag,path=sys.argv[1].split('=',1)
    methods=['AxisBF','FixedBF','Base','sinkKV']
    original=e.examples
    W.rec32base=W.rec32
    W.tag0=tag;long29.setup(tag);W.defect=long29.d
    e.Standard=Checkpoint;e.compile_map=configure;e.rec=action;e.components=capture32
    e.getplans=lambda r:{x:x for x in methods}
    e.read=lambda x:read(x) if x.exists() else []
    e.examples=subset;pro10.score=score
    e.run(tag,path,'pro10','prefix37',methods)
    shutil.copy2(tag+'_prefix3721_pro10.csv','measure37/'+tag+'_anchors.csv')
