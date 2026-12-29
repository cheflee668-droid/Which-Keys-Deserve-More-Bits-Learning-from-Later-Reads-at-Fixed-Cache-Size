'''Causal per-layer range sweep. Only one tensor changes at a time.'''
from paired30 import *
from codec29 import RHO,cast
from statistics import NormalDist
levels=[85,90,95,98]
sweep=[f'{c}{a}' for c in 'BIO' for a in levels]+['V79','V85','V90','V98','V100','NF','F','B79','I79','O79']
def keygrid(z,mode):
    y=z.transpose(-1,-2).unflatten(-1,(-1,32))
    lo,hi=y.aminmax(dim=-1,keepdim=True)
    kind=mode[0]
    t=(RHO if mode[1:]=='79' else int(mode[1:])/100.) if kind in 'BIO' else 1.
    outer=t if kind in 'BO' else 1.
    inner=t if kind in 'BI' else 1.
    f=inner/(3*outer)
    if mode=='NF':f=NormalDist().inv_cdf(.66)/NormalDist().inv_cdf(.98)
    l=cast(lo+(1-outer)*.5*(hi-lo));h=cast(hi-(1-outer)*.5*(hi-lo))
    mid=(l+h)*.5
    d=y-mid
    edges=d.abs()>(h-l)*(.25*(1+f))
    q=torch.where(edges,torch.where(d>0,h,l),mid+torch.where(d>0,f,-f)*((h-l)*.5))
    return q.flatten(-2).transpose(-1,-2)
def value(v,mode,H):
    if not mode.startswith('V'):return next(g.apply(v,'r',H,[9]))
    t=RHO if mode=='V79' else int(mode[1:])/100.
    y=g.groups(v@H,False)
    c,a,b=g.split(y,t)
    return (g.restore((c*((b-a)/3)+a).flatten(-2),False)@H.T).bfloat16().float()
def key(P,att,cs,mode):
    bias=att.k_proj.bias
    shift=0. if bias is None else bias.view(1,-1,1,128).float()
    z=P-shift
    rec=keygrid(z,mode)
    return rotate((rec+shift).bfloat16(),tuple(v[:,:P.size(2)] for v in cs)).float()
def apply(x,a,H):
    if not a:return x
    i,side,mode=a
    if side=='v':return value(x,mode,H)
    att,X,cs=orig.last
    return key(prekeys(att,X)[:,:,:x.size(2)],att,cs,mode)
def run31(tag,path,methods,title='sweep31'):
    e.Standard=Checkpoint;e.compile_map=configure;e.rec=apply;e.components=capture
    e.getplans=lambda r:{k:k for k in methods}
    e.read=lambda x:read(x) if x.exists() else []
    e.run(tag,path,'text',title,methods)
if __name__=='__main__':run31(*sys.argv[1].split('=',1),sys.argv[2:] or sweep)
