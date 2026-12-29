"""Static paired channels. A donor's upper label bit stores the highest bit of a recipient."""
import plan38 as A, latency24 as L
from vpack32 import *
def pairmap(plan):
    m=plan.shape[-1]
    tab=torch.arange(m).expand_as(plan.cpu()).clone()
    for i,row in enumerate(plan.cpu()):
        donor=(row==1).nonzero().flatten()
        receiver=(row==3).nonzero().flatten()
        assert len(donor)==len(receiver)
        tab[i,donor]=receiver
        tab[i,receiver]=donor+128
    return tab.byte().to(plan.device)
def table(plan):
    q=plan&127
    bits=torch.where(plan>=128,3,torch.where(q==torch.arange(128,device=plan.device),2,1))
    return q,bits
def swapped(code,partner,bits):
    other=code.gather(-2,partner[None,:,None,:,None].long().expand_as(code))
    return torch.where(bits[None,:,None,:,None]==1,code|((other>>1)&2),code&3)
def slow(P,b,link,first):
    partner,bits=table(link)
    y=(P-b).unflatten(2,(-1,64)).transpose(-1,-2)
    l,h,c,_=A.cells(y.unflatten(-1,(2,32)),bits[None,:,None,:,None,None])
    code=c.flatten(-2).byte()
    meta=e4(torch.cat((l,h),-1).flatten(-2))
    if first:
        l,h,c,_=A.cells(y[:,:,0,:,1:],bits[None,:,:,None])
        code[:,:,0]=F.pad(c.byte(),(1,0))
        word=P[:,:,:1].transpose(2,3).bfloat16().contiguous().view(torch.int16).int()
        meta[:,:,0]=torch.cat((e4(l),e4(h),flat16(word)),-1)
    return torch.cat((meta,labelbytes(swapped(code,partner,bits))),-1).contiguous()
def unpack38(buf,b,link,first=True):
    p,bits=table(link)
    levels=buf[...,:4].contiguous().view(torch.float8_e4m3fn).float()
    l,h=levels.unflatten(-1,(2,2)).unbind(-1)
    if first:l[:,:,0,:,1]=l[:,:,0,:,0];h[:,:,0,:,1]=h[:,:,0,:,0]
    r=buf[...,4:]
    c=torch.stack([(r>>(2*j))&3 for j in range(4)],-1).flatten(-2)
    other=c.gather(-2,p[None,:,None,:,None].long().expand_as(c))
    B=bits[None,:,None,:,None]
    x=torch.where(B==3,c|((other&2)<<1),torch.where(B==1,c&1,c))
    out=(l.unsqueeze(-1)+x.unflatten(-1,(2,32))*((h-l)/((1<<B)-1)).unsqueeze(-1)).flatten(-2)
    out=out.transpose(-1,-2).flatten(2,3)+b
    if first:out[:,:,0]=(buf[:,:,0,:,2].int()+256*buf[:,:,0,:,3].int()).short().view(torch.bfloat16)
    return out.bfloat16()
import triton
import triton.language as tl
@triton.jit
def _round(x):
    return tl.inline_asm_elementwise("cvt.rni.s32.f32 $0,$1;",constraints="=r,f",args=[x],dtype=tl.int32,is_pure=True,pack=1)
@triton.jit
def _e4(x):
    a=tl.minimum(tl.abs(x),448.)
    n=a.to(tl.int32,bitcast=True)
    q=((n+524287+((n>>20)&1))>>20)-960
    q=tl.where(a<0.015625,_round(a*512.),q)
    return q|tl.where(x<0.,128,0)
@triton.jit
def _build(P,B,T,Z,OUT,LUT,MIX:tl.constexpr):
    # 32 time steps, 16 channels, one half of a block
    id=tl.program_id(0)
    head=id//16
    half=(id//8)%2
    d=(id%8)*16+tl.arange(0,16)
    i=half*32+tl.arange(0,32)
    x=tl.load(P+head*8192+i[:,None]*128+d[None,:]).to(tl.float32)-tl.load(B+head*128+d)[None,:]
    a=tl.min(x,axis=0)
    z=tl.max(x,axis=0)
    if MIX:
        m=tl.load(T+head*128+d).to(tl.int32)
        sz=tl.where(m>=128,7,tl.where(m==d,3,1))
        lo=x<tl.sum(x,axis=0)[None,:]*(1./32.)
        count=tl.sum(lo.to(tl.int32),axis=0)
        u=tl.div_rn(tl.sum(tl.where(lo,x,0.),axis=0),tl.maximum(count,1).to(tl.float32))
        v=tl.div_rn(tl.sum(tl.where(lo,0.,x),axis=0),tl.maximum(32-count,1).to(tl.float32))
        a=tl.where((sz==1)&(count>0),u,a)
        z=tl.where(sz==1,v,z)
    else:
        sz=tl.full((16,),3,tl.int32)
    la=_e4(a)
    lz=_e4(z)
    dest=OUT+(head*128+d)*20+half*2
    tl.store(dest,la)
    tl.store(dest+1,lz)
    low=tl.load(LUT+la)
    high=tl.load(LUT+lz)
    step=tl.maximum(tl.div_rn(high-low,sz.to(tl.float32)),1.e-20)
    code=tl.maximum(_round(tl.minimum(tl.maximum(tl.div_rn(x-low[None,:],step[None,:]),0.),7.)),0)
    if MIX:
        code=tl.minimum(code,sz[None,:])
    else:
        code=tl.minimum(code,3)
    tl.store(Z+head*8192+i[:,None]*128+d[None,:],code)
@triton.jit
def _join(Z,T,OUT,MIX:tl.constexpr):
    tid=tl.program_id(0)
    head=tid//8
    d=tid%8*16+tl.arange(0,16)
    t=tl.arange(0,64)
    pos=Z+head*8192+t[:,None]*128
    x=tl.load(pos+d[None,:]).to(tl.int32)
    if MIX:
        m=tl.load(T+head*128+d).to(tl.int32)
        y=tl.load(pos+(m[None,:]&127)).to(tl.int32)
        x=tl.where((m[None,:]<128)&(m[None,:]!=d[None,:]),x|((y>>1)&2),x&3)
    words=tl.sum(tl.reshape(x<<(2*(t[:,None]%4)),(16,4,16)),axis=1)
    tl.store(OUT+(head*128+d[None,:])*20+4+tl.arange(0,16)[:,None],words)
def fast(P,b,link,lut,mix):
    B,N,T,D=P.shape
    assert T==64 and D==128
    Z=torch.empty(P.shape,device=P.device,dtype=torch.uint8)
    out=Z.new_empty((B,N,1,128,20))
    _build[(B*N*16,)](P.contiguous(),b.contiguous(),link.contiguous(),Z,out,lut,mix,num_warps=2,enable_fp_fusion=False)
    _join[(B*N*8,)](Z,link.contiguous(),out,mix,num_warps=2)
    return out
