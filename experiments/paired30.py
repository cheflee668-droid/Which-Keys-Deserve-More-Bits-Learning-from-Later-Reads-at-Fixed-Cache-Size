"""Equal-rate baselines and causal decoder interventions for range contraction."""
from origin25 import *
import origin25 as orig
from codec29 import choose,grouped,restored,labels
def single(x,time):
    t=x.transpose(-1,-2) if time else x
    v=t.unflatten(-1,(-1,64))
    l,h=v.aminmax(dim=-1,keepdim=True)
    if not time:l,h=l*.95,h*.95
    y=labels(v,l.half().float(),h.half().float())[1].flatten(-2)
    return y.transpose(-1,-2) if time else y
def alternatives(y,m):
    a=choose(y,m,'best',0)[0]
    b=choose(y,m,'fit',0)[0]
    lo,hi=y.aminmax(dim=-1,keepdim=True)
    return a,b,(y==lo)|(y==hi)
def play(x,a,H):
    if not a:return x
    i,side,mode=a
    if side=='v':
        if mode=='both64':return (single(x@H,False)@H.T).bfloat16().float()
        return orig.decode(x,a,H)
    if mode in ('post64','both64'):return single(x,True).bfloat16().float()
    att,X,cs=orig.last
    n=x.size(2)
    P=prekeys(att,X)[:,:,:n]
    if mode=='pre64':
        rec=single(P,True)
    else:
        bias=att.k_proj.bias
        mu=orig.static[i,1] if bias is None else bias.view(-1,128).float()
        m=mu[None,:,None,None,:].expand(1,-1,1,2,128).flatten(-2).unsqueeze(-1)
        y=grouped(P)
        if mode in ('full','clip'):
            z=choose(y,m,'best' if mode=='full' else 'fit',0)[0]
        else:
            full,clip,ext=alternatives(y,m)
            if mode=='repair':z=torch.where(ext,full,clip)
            elif mode=='only':z=torch.where(ext,clip,full)
            elif mode=='shift':z=torch.where(ext.roll(13,-1),full,clip)
            elif mode in ('first','front','next'):
                z=clip.clone()
                if mode=='first':z[:,:,0,:128,:4]=full[:,:,0,:128,:4]
                elif mode=='front':z[:,:,0,:128]=full[:,:,0,:128]
                else:z[:,:,0,128:]=full[:,:,0,128:]
            else:raise ValueError(mode)
        rec=restored(z)
    return rotate(rec.bfloat16(),tuple(v[:,:n] for v in cs)).float()
def run(tag,path,ds,methods):
    orig.static=torch.load(g.D/f'{tag}_const25.pt',weights_only=True,map_location='cpu').float().cuda()
    e.Standard=Checkpoint;e.compile_map=configure;e.rec=play;e.components=capture
    e.getplans=lambda r:{k:k for k in methods}
    e.read=lambda x:read(x) if x.exists() else []
    e.run(tag,path,ds,'paired30',methods)
if __name__=='__main__':
    run(*sys.argv[1].split('=',1),sys.argv[2],sys.argv[3:])
