"""Header-free origin selection. Each 32-vector serializes to ten bytes."""
import torch
F8=torch.float8_e4m3fn
def cast(x):return x.clamp(-448,448).to(F8).float()
def pack(labels,l,h,on):
    # 0x7f is a nonfinite E4M3FN bit pattern, inaccessible to finite endpoints.
    ll,hh=l.to(F8).view(torch.uint8),h.to(F8).view(torch.uint8)
    first=torch.where(on,hh,ll).masked_fill(on & (h==l),127)
    last=torch.where(on,ll,hh)
    a,b,c,d=labels.to(torch.uint8).unflatten(-1,(8,4)).unbind(-1)
    return torch.cat((first,last,a|(b<<2)|(c<<4)|(d<<6)),-1)
def unpack(record,shift):
    assert record.dtype==torch.uint8 and record.size(-1)==10
    left=record[...,:1]
    v=record[...,1:2].view(F8).float()
    flag=left==127
    u=torch.where(flag,v,left.view(F8).float())
    on=flag|(u>v)
    l=torch.minimum(u,v);h=torch.maximum(u,v)
    b=record[...,2:]
    ids=torch.stack((b&3,(b>>2)&3,(b>>4)&3,b>>6),-1).flatten(-2).float()
    return l+ids*((h-l)/3)+torch.where(on,shift,0.),on
def risk(a,b,l,h):
    s=(b-a)/3
    w=(h-l)/3
    # sum over three clipped boundary displacements
    r=0.
    for t in (.5,1.5,2.5):
        r=r+(torch.minimum(torch.maximum(l+t*w,a),b)-(a+t*s)).square()
    d=w.clamp_min(1.e-20)
    x=((a-l)/d).round().clamp(0,3)
    y=((b-l)/d).round().clamp(0,3)
    return (10*r+(x.square()+(y-3).square())*s.square())/32
def deployed(a,b,l,h):
    # Group integral of write regret plus stored-level terms. The common ideal
    # grid drops out of the gain. Translate to local coordinates for stability.
    w=b-a
    t=(h-l)/3
    first=l-a
    def low(x):
        return torch.minimum(w,x.clamp_min(0.))
    left=torch.zeros_like(w)
    u=0.
    for j in range(4):
        right=low(first+(j+.5)*t) if j<3 else w
        v=first+j*t
        width=right-left
        u=u+width*((v-(left+right)*.5).square()+width.square()/12)
        left=right
    s=t.clamp_min(1.e-20)
    x=first+(-first/s).round().clamp(0,3)*t
    y=first+((w-first)/s).round().clamp(0,3)*t-w
    return (x.square()+y.square()+30*torch.where(w>0,u/w.clamp_min(1.e-20),x.square()))/32
def labels(z,l,h):
    c=((z-l)/((h-l)/3).clamp_min(1.e-20)).round().clamp(0,3)
    return c,l+c*((h-l)/3)
def grouped(x):
    n,h,t,d=x.shape
    return x.view(n,h,t//64,2,32,d).transpose(-1,-2).flatten(3,4)
def restored(x):
    return x.unflatten(-2,(2,128)).transpose(-1,-2).flatten(2,4)
def choose(y,m,kind,count=32,test=False):
    a,b=y.aminmax(dim=-1,keepdim=True)
    l=cast(a);h=cast(b);p=cast(a-m);q=cast(b-m)
    if kind in ('shrink','fixed','fit','sorted'):return clipwrite(y,m,kind,count,test)
    if kind in ('joint','jfree'):
        score=deployed(a,b,l,h)-deployed(a-m,b-m,p,q)
    elif kind in ('risk','direct','free'):
        score=risk(a,b,l,h)
        if kind!='direct':score=score-risk(a-m,b-m,p,q)
    elif kind in ('end','endpoint','edfree'):
        score=(a-l).square()+(b-h).square()
        if kind!='endpoint':score=score-((a-m-p).square()+(b-m-q).square())
    elif kind in ('mse','gain','best'):
        score=(y-labels(y,l,h)[1]).square().mean(-1,True)
        if kind!='mse':score=score-(y-m-labels(y-m,p,q)[1]).square().mean(-1,True)
    else:raise ValueError(kind)
    if kind in ('free','best','edfree','jfree'):use=score>0
    else:
        ids=score.argsort(dim=-2,descending=True,stable=True)[...,:count,:]
        use=torch.zeros_like(a,dtype=torch.bool).scatter_(-2,ids,True)
    L=torch.where(use,p,l);H=torch.where(use,q,h)
    off=torch.where(use,m,0.)
    c,expected=labels(y-off,L,H)
    packed=pack(c,L,H,use)
    z,selected=unpack(packed,m)
    assert packed.nbytes*32==10*y.numel()
    if test:
        assert torch.equal(selected,use)
        assert torch.equal(z,expected+off)
        assert torch.isfinite(z).all()
    return z,use
def selfcheck():
    # Exhaustive sorted finite endpoint byte pairs, including signed zeros and ties.
    values=torch.arange(256,device='cuda').byte().view(F8).float()
    values=values[values.isfinite()]
    l,h=[s.reshape(-1,1) for s in torch.meshgrid(values,values,indexing='ij')]
    ok=(l<=h).flatten()
    l=l[ok];h=h[ok]
    c=torch.arange(32,device=l.device).remainder(4).expand(len(l),32)
    for on in [torch.ones_like(l,dtype=torch.bool),torch.zeros_like(l,dtype=torch.bool)]:
        z,o=unpack(pack(c,l,h,on),torch.tensor(2.,device=l.device))
        assert torch.equal(o,on) and torch.equal(z,l+c*((h-l)/3)+2*on)
    print('verified endpoint representations',2*len(c),flush=True)

RHO=(192-4224**.5)/160
def clipwrite(y,m,kind,count=0,test=False):
    # Compare width 1 to the stationary point of the endpoint-plus-uniform model.
    a,b=y.aminmax(dim=-1,keepdim=True)
    pad=(1-RHO)*.5*(b-a)
    def candidate(off):
        x=a-off;z=b-off
        l,h=cast(x),cast(z)
        p,q=cast(x+pad),cast(z-pad)
        if kind=='fixed':return p,q,x*0
        if kind in ('fit','sorted'):
            v=y-off
            lo=(v-labels(v,l,h)[1]).square().mean(-1,True)
            hi=(v-labels(v,p,q)[1]).square().mean(-1,True)
        elif kind=='shrink':
            lo=deployed(x,z,l,h)
            hi=deployed(x,z,p,q)
        else:raise ValueError(kind)
        sw=hi<lo
        return torch.where(sw,p,l),torch.where(sw,q,h),torch.minimum(lo,hi)
    l,h,r=candidate(0.)
    p,q,s=candidate(m)
    if kind=='fixed':use=torch.ones_like(a,dtype=torch.bool)
    elif count:
        ids=(r if kind=='sorted' else r-s).argsort(dim=-2,descending=True,stable=True)[...,:count,:]
        use=torch.zeros_like(a,dtype=torch.bool).scatter_(-2,ids,True)
    else:use=r>s
    L=torch.where(use,p,l);H=torch.where(use,q,h)
    off=torch.where(use,m,0.)
    c,expected=labels(y-off,L,H)
    record=pack(c,L,H,use)
    z,selected=unpack(record,m)
    assert record.nbytes*32==10*y.numel()
    if test:
        assert torch.equal(selected,use) and torch.equal(z,expected+off)
        assert torch.isfinite(z).all()
    return z,use
