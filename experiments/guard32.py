"""Sealed-block exception coding and causal comparisons."""
from sweep31 import *
import rate31,gzip
def coarsen(x):
    # Keep the high twelve bits of the native BF16 key, including sign and exponent.
    z=x.bfloat16().contiguous().view(torch.int16)
    return (z & -16).view(torch.bfloat16).float()
def project(y,lo,hi):
    labels=((y-lo)/((hi-lo)/3).clamp_min(1.e-20)).round().clamp(0,3)
    return labels,lo+labels*((hi-lo)/3)
def options(P,shift):
    # [batch, head, block, coordinate, time]
    u=P.unflatten(2,(-1,64)).transpose(-1,-2)
    b=shift.unsqueeze(-1)
    y=u-b
    lo,hi=y.unflatten(-1,(2,32)).aminmax(dim=-1)
    l,h=cast(lo),cast(hi)
    c,f=project(y.unflatten(-1,(2,32)),l.unsqueeze(-1),h.unsqueeze(-1))
    c,f=c.flatten(-2),f.flatten(-2)+b
    idx=(y-y.mean(-1,True)).abs().argmax(-1,True)
    mask=(torch.arange(64,device=y.device)==idx)
    low=cast(y.masked_fill(mask,torch.inf).amin(-1,True))
    high=cast(y.masked_fill(mask,-torch.inf).amax(-1,True))
    d,t=project(y,low,high)
    pivot=coarsen(u.gather(-1,idx))
    alt=torch.where(mask,pivot,t+b)
    return u,f,alt,(l,h,c,low,high,d,idx,pivot)
def probe(q,K):
    # The four probes per query head are from the current sealed block.
    # Offset their rotary phase by one block to remove self matches.
    a=q.unflatten(-2,(-1,64))[:,:,:,:,7::16,:]
    a=a.transpose(2,3).flatten(3,4)
    z=K.unflatten(-2,(-1,64))
    return (a@z.transpose(-1,-2))*(128**-.5)
def rotprobe(q,c64):
    z1,z2=q.chunk(2,-1)
    return q*c64[0].float()+torch.cat((-z2,z1),-1)*c64[1].float()
def reassemble(x):
    return x.transpose(-1,-2).flatten(2,3).bfloat16()
def decision(P,shift,q,cs,method,offset=0):
    u,f,a,fields=options(P,shift)
    # Residuals are evaluated after the final BF16 cast.
    df=(u-f.bfloat16().float()).square()
    da=(u-a.bfloat16().float()).square()
    gain=df-da
    if method=='MSE':
        choose=gain.sum(-1,True)>0
    else:
        n=P.shape[2]
        ext=tuple(z[:,64:65,None,:] for z in cs)
        qr=rotprobe(q[:,:,:,:n,:],ext)
        K=rotate(P.bfloat16(),tuple(z[:,offset:offset+n] for z in cs)).float()
        prob=probe(qr,K).softmax(-1)
        w=prob.mean(-2,True)
        weight=w+1./256
        choose=(gain*weight).sum(-1,True)>0
        if method in ['Odds','Rank','GainRank']:
            # Compare conditional KL on the same probes before spending the budget.
            def cost(Y):
                new=rotate(reassemble(Y),tuple(z[:,offset:offset+n] for z in cs)).float()
                return -(prob*probe(qr,new).log_softmax(-1)).sum(-1).mean(-1)[...,None,None]
            choose=choose & (cost(torch.where(choose,a,f)) < cost(f))
        if method in ['Rank','GainRank']:
            rank=df.mean(-1,True) if method=='Rank' else gain.mean(-1,True)
            order=rank.argsort(dim=-2,descending=True,stable=True)
            choose=order.argsort(dim=-2)<choose.sum(-2,True)
    return choose,f,a,fields
def anchor(P,shift):
    y=P[:,:,1:64]-shift
    fit=rate31.affine(y.transpose(-1,-2)).transpose(-1,-2)
    return torch.cat([P[:,:,:1],fit+shift],2).bfloat16()
def writer(P,shift,q,cs,method):
    pick,f,a,_=decision(P,shift,q,cs,method)
    out=reassemble(torch.where(pick,a,f))
    if method!='Free':out[:,:,:64]=anchor(P,shift)
    return out
def capture32(mod,X,cs):
    global query
    ans=orig.capture(mod,X,cs)
    query=ans[0]
    return ans
def rec32(x,act,H):
    if not act:return x
    i,side,method=act
    if method in ['sinkK','sinkKV']:return rate31.op(x,act,H)
    if method=='F':return apply(x,act,H)
    if method=='D64':
        if side=='v':return defect.defect_values(x,64)
        att,X,cs=orig.last
        defect.current=i;defect.before=prekeys(att,X)[:,:,:x.size(2)].bfloat16();defect.rope=cs
        return defect.defect_keys(tag0,x.size(2),5.5)
    if side=='v':return value(x,'F',H)
    att,X,cs=orig.last
    n=x.size(2)
    P=prekeys(att,X)[:,:,:n]
    shift=att.k_proj.bias
    shift=torch.zeros((1,P.size(1),1,128),device=P.device) if shift is None else shift.view(1,-1,1,128).float()
    out=writer(P,shift,query,cs,method)
    return rotate(out,tuple(z[:,:n] for z in cs)).float()
def stories(m,tag,ds):
    src=gzip.decompress((g.D/'Tiny1600.txt.gz').read_bytes()).decode().split('<|endoftext|>')
    # Exclude the full earlier document sample even if its last ID exceeds 255.
    prior=0
    seq=[]
    for j,text in enumerate(src):
        ids=m.tok.encode(text.strip(),add_special_tokens=False).ids
        if len(ids)>=192:prior+=1
        if prior<=128 or j<256 or len(ids)<192:continue
        seq.append((torch.tensor(ids[:192]),('newstory',j,0)))
        if len(seq)==128:break
    assert len(seq)==128,len(seq)
    return [(torch.stack([t for t,_ in seq[j:j+16]]),[u for _,u in seq[j:j+16]]) for j in range(0,128,16)]
def main(tag,path,study,methods):
    global tag0,defect
    tag0=tag
    if 'D64' in methods:
        import long29
        long29.setup(tag);defect=long29.d
    if study=='story':e.examples=stories
    e.Standard=Checkpoint;e.compile_map=configure;e.rec=rec32;e.components=capture32
    e.getplans=lambda r:{m:m for m in methods}
    e.read=lambda f:read(f) if f.exists() else []
    e.run(tag,path,'text',study+'32',methods)
if __name__=='__main__':main(*sys.argv[1].split('=',1),sys.argv[2],sys.argv[3:])
