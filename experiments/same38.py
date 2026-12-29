"""Offline, within-head bit assignment. No request-dependent precision metadata."""
from pilot38 import *
import numpy as np,os
def shift0(P,att):
    b=att.k_proj.bias
    return P.new_zeros(1,P.shape[1],1,128) if b is None else b.view(1,-1,1,128).float()
def cells(y,bits):
    # y ends in (channel,group,token), bits broadcast to y.
    lo,hi=y.aminmax(dim=-1,keepdim=True)
    below=y<y.mean(-1,True)
    n=below.sum(-1,True)
    l=torch.where(below,y,0.).sum(-1,True)/n.clamp_min(1)
    h=torch.where(below,0.,y).sum(-1,True)/(y.shape[-1]-n).clamp_min(1)
    a=cast(torch.where(bits==1,torch.where(n>0,l,h),lo))
    b=cast(torch.where(bits==1,h,hi))
    step=(b-a)/((1<<bits)-1)
    c=torch.minimum(((y-a)/step.clamp_min(1.e-20)).round().clamp_min(0),(1<<bits)-1)
    return a,b,c,a+c*step
def reconstruct(P,shift,plan):
    y=(P-shift).transpose(-1,-2)
    bits=plan[None,:,:,None,None]
    out=cells(y.unflatten(-1,(-1,32)),bits)[-1].flatten(-2)
    out[:,:,:,:1]=y[:,:,:,:1]
    out[:,:,:,1:64]=cells(y[:,:,:,1:64],bits[...,0])[-1]
    v=out.transpose(-1,-2)+shift
    v[:,:,:1]=P[:,:,:1]
    return v.bfloat16()
def allocate(cost):
    # Exact dynamic program, states count extra bits above one bit per channel.
    h,c,d=cost.shape
    assert (c,d)==(128,3)
    a=np.full((h,129),np.inf)
    a[:,0]=0
    trace=[]
    for j in range(c):
        opt=np.stack([np.pad(a,((0,0),(b,0)),constant_values=np.inf)[:,:129]+cost[:,j,b,None] for b in range(3)],-1)
        trace.append(opt.argmin(-1))
        a=opt.min(-1)
    t=np.full(h,128);plan=[]
    for v in trace[::-1]:
        b=v[np.arange(h),t];plan.append(b+1);t=t-b
    assert not t.any()
    result=np.stack(plan[::-1],1)
    assert (result.sum(1)==256).all()
    return result
def scores(P,q,K,cs,shift):
    B,H,N,D=P.shape
    # Residuals in the pre-rotary basis, with the same first-position rule.
    err=[reconstruct(P,shift,torch.full((H,D),b,device=P.device,dtype=torch.int32)).float()-P for b in [1,2,3]]
    A=torch.stack([x.square().mean((0,2)) for x in err],-1)
    proj=torch.zeros_like(A);local=torch.zeros_like(A);envelope=torch.zeros_like(A,dtype=torch.double)
    for r in range(95,N,64):
        n=r//64*64
        u=q[:,:,:,r,:]*(128**-.5)
        att=(u@K[:,:,:n].transpose(-1,-2))
        mass=torch.logsumexp(att,-1)-torch.logsumexp(u@K[:,:,:r+1].transpose(-1,-2),-1)
        prob=(att.softmax(-1)*mass.exp().unsqueeze(-1)).unsqueeze(-1)
        a,b=u.chunk(2,-1)
        h=u.unsqueeze(-2)*cs[0][:,None,None,:n].float()+torch.cat((b,-a),-1).unsqueeze(-2)*cs[1][:,None,None,:n].float()
        for j,x in enumerate(err):
            z=h*x[:,:,None,:n]
            proj[...,j]+=z.square().mean((0,2,3))
            local[...,j]+=(prob*z.square()).sum((0,2,3))
            f=z.double()
            envelope[...,j]+=(prob*(f.expm1()-f)).sum((0,2,3))
    return dict(Raw=A,Energy=proj,Weighted=local,Mass=envelope)
names=['Mass']
@torch.inference_mode()
def calibrate(tag,path):
    g.settings();m=Checkpoint(path)
    ids=m.ids('validation',512,16,12288)
    E=m.param(m.root+'embed_tokens.weight')
    batches=[E[x].bfloat16() for x in ids.split(2)]
    pos,cs=m.position(batches[0][:1].cuda())
    rows=[]
    for i in range(m.cfg.num_hidden_layers):
        l=m.layer(i);att=l.self_attn
        for j,x in enumerate(batches):
            X=x.cuda();u=l.input_layernorm(X)
            q,K,_,_=components(att,u,cs)
            P=prekeys(att,u)
            costs=scores(P,q,K,cs,shift0(P,att))
            if j==0:total=costs
            else:
                for key in names:total[key]+=costs[key]
            x.copy_(l(X,position_ids=pos,position_embeddings=cs))
        for k0 in names:
            cc=total[k0].double().cpu().numpy()
            assert np.isfinite(cc).all()
            plan=allocate(cc)
            for h in range(m.h):
                for c in range(128):
                    rows.append(dict(layer=i,head=h,channel=c,rule=k0,bits=plan[h,c],one=cc[h,c,0],two=cc[h,c,1],three=cc[h,c,2]))
        del att,l
        if i%5==0:g.log('cal',tag,i,torch.cuda.max_memory_allocated()//1048576)
    save(g.D/'measure38'/f'{tag}_same.part',rows)
    (g.D/'measure38'/f'{tag}_same.part').replace(g.D/'measure38'/f'{tag}_same.csv')
    g.log('DONE fit',tag)
def loadplan(tag):
    rows=read(g.D/'measure38'/f'{tag}_same.csv')
    D=max(int(r['layer']) for r in rows)+1
    return {k:torch.tensor([int(x['bits']) for x in rows if x['rule']==k],device='cuda',dtype=torch.int32).view(D,-1,128) for k in names}
def top(x,act,H):
    if not act or act[2] not in schemes:return action(x,act,H)
    i,side,name=act
    r,f=schemes[name]
    if side=='v':return val38(x,H,f)
    att,X,cs=orig.last
    n=x.size(2);P=prekeys(att,X)[:,:,:n]
    rec=reconstruct(P,shift0(P,att),layouts[r][i])
    return rotate(rec,tuple(t[:,:n] for t in cs)).float()
schemes={r:(r,'First') for r in names}
from held38 import held
import mcombo37 as D, pilot38
def equal(x,act,H):
    if act and act[2]=='Mass':return top(x,act,H)
    return D.hybrid(x,act,H)
if __name__=='__main__':
    tag,path=sys.argv[1].split('=',1)
    if not (g.D/'measure38'/f'{tag}_same.csv').exists():calibrate(tag,path)
    layouts=loadplan(tag);D.tag=tag;D.long29.setup(tag)
    pilot38.action=equal
    run38(tag,path,held,['Mass','D32','D32fixed'],'same38')
