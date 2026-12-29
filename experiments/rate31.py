'''Decoder audits of equal-rate exceptions and label-width sensitivity. Emulated fields.'''
import sweep31 as a
from sweep31 import *
wide=[s+str(b)+t for s in ['dense','mixed'] for b in [3,4] for t in ('full','clip','inner','mild')]
controls=['sinkK','sinkKV','sparse','shared']
def affine(y,t=1.,b=2,kind='full'):
    lo,hi=y.aminmax(dim=-1,keepdim=True)
    p=(hi-lo)*(.5*(1-t))
    if kind=='inner':p=0.
    l,h=cast(lo+p),cast(hi-p)
    if kind=='inner':
        # Contract all nonextreme levels by t. Compare to each endpoint explicitly.
        c=(l+h)*.5
        gap=(h-l)*(t/(2**b-1))
        low=l+(1-t)*.5*(h-l)
        idx=((y-low)/gap.clamp_min(1.e-20)).round().clamp(1,2**b-2)
        inner=low+gap*idx
        return torch.where(y<(l+low+gap)*.5,l,torch.where(y>(h+h-(low-l)-gap)*.5,h,inner))
    step=(h-l)/(2**b-1)
    return l+step*((y-l)/step.clamp_min(1.e-20)).round().clamp(0,2**b-1)
def alt(z,mode,i):
    if mode.startswith('sink'):
        x=keygrid(z,'F')
        x[:,:,:1]=z[:,:,:1]
        x[:,:,1:64]=affine(z[:,:,1:64].transpose(-1,-2)).transpose(-1,-2)
        return x
    if mode in ('sparse','shared'):
        y=z.transpose(-1,-2).unflatten(-1,(-1,64))
        if mode=='shared':return affine(y).flatten(-2).transpose(-1,-2)
        # One absolute-residual outlier, stored in BF16 before bias subtraction.
        idx=(y-y.mean(-1,True)).abs().argmax(-1,True)
        rank=torch.arange(64,device=z.device)
        tail=rank-(rank>idx).int()
        l=cast(y.masked_fill(rank==idx,torch.inf).amin(-1,True))
        h=cast(y.masked_fill(rank==idx,-torch.inf).amax(-1,True))
        xx=labels(y,l,h)[1]
        # First four nonspecial entries use one bit. Indices are implicit.
        inner=l+(h-l)*torch.where(y>(l+h)*.5,.75,.25)
        return torch.where(rank==idx,y,torch.where(tail<4,inner,xx)).flatten(-2).transpose(-1,-2)
    b=int(mode[5]);kind=mode[6:]
    t=1. if kind=='full' else .95 if kind=='mild' else RHO
    y=z.transpose(-1,-2).unflatten(-1,(-1,32))
    out=affine(y,t,b,kind)
    if mode.startswith('mixed'):
        # A deterministic schedule, no per-channel header. Exactly 256 bits per
        # 128 coordinates per token, apart from the common endpoint fields.
        r=(torch.arange(128,device=z.device)+i)%128
        top=64 if b==3 else 42
        assert b*top+(b-2)*top+2*(128-(b-1)*top)==256
        low=affine(y,.5,1)
        mask=r[:,None,None]
        out=torch.where(mask<top,out,torch.where(mask<(b-1)*top,low,affine(y)))
    return out.flatten(-2).transpose(-1,-2)
def altkey(P,att,cs,mode,i):
    shift=0. if att.k_proj.bias is None else att.k_proj.bias.view(1,-1,1,128).float()
    return rotate((alt(P-shift,mode,i)+shift).bfloat16(),tuple(v[:,:P.size(2)] for v in cs)).float()
def op(x,act,H):
    if not act:return x
    i,side,mode=act
    if side=='v':
        y=value(x,'F',H)
        if mode=='sinkKV':
            y[:,:,:1]=x[:,:,:1]
            z=(x[:,:,1:55]@H).unflatten(-1,(2,64))
            l,h=z.aminmax(dim=-1,keepdim=True)
            y[:,:,1:55]=(labels(z,cast(.95*l),cast(.95*h))[1].flatten(-2)@H.T).bfloat16().float()
        return y
    att,X,cs=orig.last
    return altkey(prekeys(att,X)[:,:,:x.size(2)],att,cs,mode,i)
if __name__=='__main__':
    a.apply=op
    a.run31(*sys.argv[1].split('=',1),sys.argv[2:] or controls+wide,'rate31')
