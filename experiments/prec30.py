"""FP16 endpoint sensitivity. K costs 20 bytes at g=64 or 24 at g=32. Hold values fixed."""
from paired30 import *
from codec29 import cast,RHO,pack,unpack
def level(z,shift,mode):
    width=int(mode[-2:]);kind=mode[:-2]
    y=(z-shift).transpose(-1,-2).unflatten(-1,(-1,width))
    l,h=y.aminmax(dim=-1,keepdim=True)
    rho=RHO if kind=='contract' else 1.
    u=(l+(h-l)*.5*(1-rho)).half().float()
    v=(h-(h-l)*.5*(1-rho)).half().float()
    a=RHO/3 if kind=='inside' else 1./3
    d=(y-(u+v)*.5)
    bound=(v-u)*(.25*(1+a))
    middle=(u+v)*.5+torch.where(d>0,a,-a)*((v-u)*.5)
    out=torch.where(d.abs()>bound,torch.where(d>0,v,u),middle)
    return out.flatten(-2).transpose(-1,-2)+shift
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
    methods=[key+str(w) for w in (64,32) for key in ('uniform','contract','inside')]
    e.Standard=Checkpoint;e.compile_map=configure;e.rec=applygrid;e.components=capture
    e.getplans=lambda r:{k:k for k in methods}
    e.read=lambda x:read(x) if x.exists() else []
    e.run(tag,path,ds,'prec30',methods)
