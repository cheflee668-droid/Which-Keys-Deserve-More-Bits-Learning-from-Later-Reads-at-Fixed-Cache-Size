"""Direct deployment of rounded offset/step interpolation on a finite grid."""
import torch
from kv8 import Model,log,matrix,components,record,D,groups,restore
import os,sys,math
def settings():
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(float(os.getenv('CAP','.23')))
def loadmodel(path):
    return Model(path)
def fields(z,cl):
    lo,hi=torch.aminmax(z,dim=-1,keepdim=True)
    a=lo*cl;s=((hi-lo)*cl/3).clamp_min(2.**-24)
    c=((z-a)/s).round().clamp(0,3)
    a=a.half().float();s=s.half().float()
    mc=c.mean(-1,True);mx=z.mean(-1,True)
    vc=(c-mc).square().sum(-1,True)
    sn=((z-mx).square().sum(-1,True)/vc.clamp_min(1.e-10)).sqrt().clamp(2.**-24,65504.).half().float()
    sn=torch.where(vc>0,sn,s)
    an=(mx-sn*mc).half().float()
    return c,s,a,sn,an
def interp(f,lamb):
    c,s,a,t,b=f
    return c,(s*(1-lamb)+t*lamb).half().float(),(a*(1-lamb)+b*lamb).half().float()
def split(z,cl):
    z=z.unflatten(-1,(2,32))
    a,b=torch.aminmax(z,dim=-1,keepdim=True)
    a=(a*cl).clamp(-448,448).to(torch.float8_e4m3fn).float()
    b=(b*cl).clamp(-448,448).to(torch.float8_e4m3fn).float()
    s=(b-a)/3
    c=((z-a)/s.clamp_min(1.e-20)).round().clamp(0,3)
    return c,a,b
def apply(x,ax,H,levels):
    if ax=='r':x=x@H
    cl=.95 if ax=='r' else 1.
    z=groups(x,ax=='t')
    def dec(y):
        y=restore(y,ax=='t')
        return (y@H.T if ax=='r' else y).bfloat16().float()
    f=None
    for u in levels:
        if u==9:
            c,a,b=split(z,cl)
            y=(c*((b-a)/3)+a).flatten(-2)
        else:
            if not f:f=fields(z,cl)
            c,s,a=interp(f,u/8.)
            y=c*s+a
        yield dec(y)
def collect(H,q,K,V,i,offset,domain):
    b,h,T,d=K.shape
    ids=torch.arange(95,T,32,device=K.device)
    idx=torch.arange(T,device=K.device)[None]
    prefix=ids[:,None]//64*64>idx
    Q=q.index_select(-2,ids)*d**-.5
    z=(Q@K.mT.unsqueeze(2)).masked_fill(ids[:,None]<idx,-torch.inf)
    p=z.softmax(-1)
    lse=z.logsumexp(-1)
    w=p*prefix
    for side,x in [('k',K),('v',V)]:
        norm=x[:,:,:-64].square().flatten(2).sum(-1).clamp_min(1.e-18)
        for ax in ('ftr' if side=='k' else 'fr'):
            out=[]
            for y in apply(x,ax,H,range(10)):
                dx=y-x
                mse=dx[:,:,:-64].square().flatten(2).sum(-1)/norm
                if side=='k':
                    u=(Q@dx.mT.unsqueeze(2))*prefix
                    loss=(z+u).logsumexp(-1)-lse-(p*u).sum(-1)
                else:
                    loss=(w@dx.unsqueeze(2)).square().sum(-1)
                out.extend([mse,loss.double().flatten(2).sum(-1)])
            data=torch.stack(out,-1).cpu().tolist()
            for l in range(b):
                for j in range(h):
                    yield dict(layer=i,head=j,side=side,axis=ax,domain=domain,segment=offset+l,**dict(zip([y+str(x) for x in range(10) for y in ('m','d')],data[l][j])))
@torch.inference_mode()
def calibrate(tag,path):
    m=loadmodel(path);H=matrix(m)
    src=[('wiki',m.ids('validation',2048,16,12288)),('story',m.ids('story',2048,8,0))]
    src += [(y,m.ids(ds,32768,6,0)[:,2048:4096]) for ds,y in [('test','heldwiki'),('worked','heldgsm')]]
    E=m.param(m.root+'embed_tokens.weight')
    B=int(os.getenv('BATCH','2'))
    data=[(ds,j*B,E[t].bfloat16()) for ds,s in src for j,t in enumerate(s.split(B))]
    pos,cs=m.position(data[0][2][:1].cuda())
    rows=[]
    for i in range(m.cfg.num_hidden_layers):
        l=m.layer(i);att=getattr(l,'self_attn',None)
        for ds,j,x in data:
            y=x.cuda()
            if att is not None:
                q,key,v,g=components(att,l.input_layernorm(y),cs)
                rows.extend(collect(H,q,key,v,i,j,ds))
                del q,key,v,g
            x.copy_(l(y,position_ids=pos,position_embeddings=cs))
            del y
        del l,att
        if i%4==0:log('cal',tag,i,len(rows),torch.cuda.max_memory_allocated()//1048576)
    record(D/f'{tag}_cal21.csv',rows)
    log('cal DONE',tag,len(rows))
if __name__=='__main__':
    settings()
    calibrate(*sys.argv[1].split('=',1))
