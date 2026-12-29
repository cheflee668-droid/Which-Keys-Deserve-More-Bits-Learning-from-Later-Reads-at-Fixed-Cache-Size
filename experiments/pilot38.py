"""Validation screen. One family of inner-only key grids and fixed-rate value reconstructions."""
import trade32 as T,guard32 as W, math32, shutil
from trade32 import *
def stats(y):
    mu=y.mean(-1,True)
    v=y-mu
    return mu,v.square().mean(-1,True).sqrt()
def fit(y,factor=0.):
    l,h=y.aminmax(dim=-1,keepdim=True)
    mu,sd=stats(y)
    mid=(l+h)/2;r=(h-l)*.5
    a,b=cast(mid-.82*r),cast(mid+.82*r)
    for _ in range(2):
        code,_=project(y,a,b)
        cm,cs=stats(code)
        q=code-cm
        slope=(y*q).mean(-1,True)/cs.square().clamp_min(1e-12)
        # Interpolate between minimum MSE and equal variance.
        slope=slope*(1-factor)+factor*sd/cs.clamp_min(1e-6)
        slope=torch.where(cs>0,slope,torch.zeros_like(slope))
        a,b=cast(mu-cm*slope),cast(mu+(3-cm)*slope)
    return a,b,project(y,a,b)[0]
def inner(y,policy):
    l,h=y.aminmax(dim=-1,keepdim=True);l,h=cast(l),cast(h)
    def grid(f):
        mid=(l+h)*.5;r=(h-l)*.5
        t=y-mid
        return mid+r*torch.where(t>0,1.,-1.)*torch.where(t.abs()>(1+f)*.5*r,1.,f)
    x,z=grid(1/3),grid(1/6)
    if policy=='Sixth':return z
    def loss(w):
        u=w-y
        return u.square().mean(-1,True)+(8. if policy=='Mean' else 0.)*u.mean(-1,True).square()
    return torch.where(loss(z)<loss(x),z,x)
def key38(P,shift,key):
    if key=='First':return rate31.alt(P-shift,'sinkK',0)+shift
    y=(P-shift).transpose(-1,-2).unflatten(-1,(-1,32))
    out=inner(y,key).flatten(-2).transpose(-1,-2)+shift
    out[:,:,:64]=anchor(P,shift)
    return out
def val38(x,H,fmt):
    if fmt=='First':return value(x,'F',H)
    y=(x@H).unflatten(-1,(4,32))
    if fmt=='Clip':return value(x,'V79',H)
    if fmt in ('Fit','Var','Mid'):
        a,b,c=fit(y,{'Fit':0.,'Var':1.,'Mid':.5}[fmt])
        out=a+c*((b-a)/3.)
    else:raise ValueError(fmt)
    return (out.flatten(-2)@H.T).bfloat16().float()
styles={'Sixth':('Sixth','First'),'Inner':('Inner','First'),'Mean':('Mean','First'),'Clip':('First','Clip'),'Fit':('First','Fit'),'Var':('First','Var'),'Mid':('First','Mid'),'Combo':('Inner','Fit')}
def action(x,act,H):
    if not act or act[2] not in styles:return T.routed(x,act,H)
    i,side,rule=act
    kfmt,vfmt=styles[rule]
    if side=='v':return val38(x,H,vfmt)
    att,X,cs=orig.last
    P=prekeys(att,X)[:,:,:x.size(2)]
    bias=att.k_proj.bias
    b=0. if bias is None else bias.view(1,-1,1,128).float()
    Z=key38(P,b,kfmt)
    return rotate(Z.bfloat16(),tuple(t[:,:P.size(2)] for t in cs)).float()
def validate(m,tag,ds):
    ids=m.ids('validation',512,32,24576)
    return [(ids[j:j+8],[('val',i,0) for i in range(j,j+8)]) for j in range(0,len(ids),8)]
def run38(tag,path,panel,methods,title):
    e.examples=panel
    W.rec32base=basewrite;W.rec32=action
    W.main(tag,path,title,methods)
    out=Path('measure38')/(tag+'_'+title+'.csv')
    shutil.copy2(tag+'_'+title+'3221_text.csv',out.with_suffix('.part'))
    out.with_suffix('.part').replace(out)
basewrite=W.rec32
if __name__=='__main__':
    tag,path=sys.argv[1].split('=',1)
    run38(tag,path,validate,['sinkK','MSE',*styles],'pilot38')
