"""Same E4 endpoints, two-bit indices. No per-group format selection."""
from paired30 import *
from codec29 import cast,RHO,pack,unpack
def codegrid(y,mode):
    lo,hi=y.aminmax(dim=-1,keepdim=True)
    outer=RHO if mode in ('contract','outside') else 1.
    inner=RHO if mode in ('contract','inside') else 1.
    low=cast(lo+(1-outer)*.5*(hi-lo))
    high=cast(hi-(1-outer)*.5*(hi-lo))
    f=inner/(3*outer)
    mid=(low+high)*.5
    x=y-mid
    edge=x.abs()>(high-low)*(.25*(1+f))
    c=torch.where(x>0,2+edge.int(),1-edge.int())
    c=torch.where(high==low,0,c)
    first,second=low.to(torch.float8_e4m3fn).view(torch.uint8),high.to(torch.float8_e4m3fn).view(torch.uint8)
    a,b,c0,d=c.to(torch.uint8).unflatten(-1,(8,4)).unbind(-1)
    buf=torch.cat((first,second,a|(b<<2)|(c0<<4)|(d<<6)),-1)
    assert buf.nbytes*32==10*y.numel()
    left=buf[...,:1].view(torch.float8_e4m3fn).float()
    right=buf[...,1:2].view(torch.float8_e4m3fn).float()
    b=buf[...,2:]
    idx=torch.stack((b&3,(b>>2)&3,(b>>4)&3,b>>6),-1).flatten(-2)
    return torch.where(idx==0,left,torch.where(idx==3,right,(left+right)*.5+torch.where(idx==1,-f,f)*((right-left)*.5)))
def level(z,shift,mode):
    return restored(codegrid(grouped(z-shift),mode))+shift
def applygrid(x,a,H):
    if not a or a[1]=='v':return orig.decode(x,a,H)
    i,side,mode=a
    att,X,cs=orig.last
    n=x.size(2)
    P=prekeys(att,X)[:,:,:n]
    bias=att.k_proj.bias
    shift=0. if bias is None else bias.view(1,-1,1,128).float()
    return rotate(level(P,shift,mode).bfloat16(),tuple(v[:,:n] for v in cs)).float()
if __name__=='__main__':
    tag,path=sys.argv[1].split('=',1)
    ds=sys.argv[2]
    methods=['uniform','contract','inside','outside']
    e.Standard=Checkpoint;e.compile_map=configure;e.rec=applygrid;e.components=capture
    e.getplans=lambda r:{k:k for k in methods}
    e.read=lambda x:read(x) if x.exists() else []
    e.run(tag,path,ds,'levels30',methods)
