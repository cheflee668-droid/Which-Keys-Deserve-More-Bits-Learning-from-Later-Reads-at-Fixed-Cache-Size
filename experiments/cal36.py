"""Out-of-sample CDF check and CUDA allocation measurements."""
from trade32 import *
from vpack32 import encode,vpack
import latency24 as L
import gc
def budget(P,Q,V,cs,b,H,i):
    packed=[]
    plan=[('r',torch.arange(P.size(1),device=P.device),9)]
    for rule in ['sinkK','MSE','Odds','Joint']:
        def seal():
            K=encode(P,b,Q,cs,'Odds' if rule=='Joint' else rule,False)
            if rule=='Joint':V1,V2,_=vpack(P,Q,cs,V,H,rule)
            else:V1,V2=L.encode(V,plan,H)[0]
            return K,V1,V2
        for _ in range(2):seal()
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.reset_peak_memory_stats()
        base=torch.cuda.memory_allocated()
        buf=seal()
        torch.cuda.synchronize()
        sz=sum(z.nbytes for z in buf)
        assert sz==5120*P.size(1)
        packed.append(dict(layer=i,method=rule,bytes=sz,live=torch.cuda.memory_allocated()-base,peak=torch.cuda.max_memory_allocated()-base,querybytes=Q.numel()*2 if rule in ['Odds','Joint'] else 0))
        del buf
    return packed
def groups(K):
    return K.transpose(-1,-2).unflatten(-1,(-1,32))[...,:-2,:].flatten(1,3)
def score(X,cdf,first):
    a,b=X.aminmax(dim=-1)
    l,h=fp(a),fp(b)
    W=b-a
    def loss(x):
        stored=((x-l)/((h-l)/3).clamp_min(1.e-20)).round().clamp(0,3)
        return (a+stored*(W/3)-x).square()
    ext=loss(a)+loss(b)
    s=W.unsqueeze(-1)/3
    c=((X-l[...,None])/((h-l)[...,None]/3).clamp_min(1.e-20)).round().clamp(0,3)
    n=((X-a[...,None])/s.clamp_min(1.e-20)).round().clamp(0,3)
    risk=(((a[...,None]+c*s-X).square()-(a[...,None]+n*s-X).square()).clamp_min(0)).mean(-1)
    uniform=torch.zeros_like(a)
    empir=torch.zeros_like(a)
    for t in (1/6,1/2,5/6):
        z=((l-a+(h-l)*t)/W.clamp_min(1.e-20)).clamp(0,1)
        uniform+=(z-t).square()*W.square()/3
        # CDF evaluated at the upper end. Half-open intervals (left, right].
        idx=torch.searchsorted(cdf,z.double(),right=True)
        j=torch.searchsorted(cdf,t,right=True)
        empir+=2/3*W.square()*((first[idx]-first[j]-t*(idx-j))/len(cdf)).float()
    uniform=(uniform*30+ext)/32
    empir=(empir*30+ext)/32
    v={'total':risk.sum(1),'groups':torch.ones_like(a).sum(1)}
    count=math.ceil(.01*a.size(1))
    for key,u in [('uniform',uniform),('empirical',empir),('endpoint',(l-a).square()+(h-b).square()),('oracle',risk)]:
        end=u.topk(count,dim=1).values[:,-1:]
        mask=u>end
        tie=u==end
        frac=(count-mask.sum(1))/tie.sum(1)
        v[key]=(mask*risk).sum(1)+frac*(tie*risk).sum(1)
        if key in ('uniform','empirical'):
            v[key+'Total']=u.sum(1)
            v[key+'Abs']=(u-risk).abs().sum(1)
    return v
@torch.inference_mode()
def run(tag,path):
    g.settings();m=Checkpoint(path);H=k.matrix(m)
    E=m.param(m.root+'embed_tokens.weight')
    src=[m.ids('validation',2048,4,12288)]+[m.ids(ds,32768,6,0)[:,2048:4096] for ds in ['test','worked']]
    X=E[torch.cat(src)].bfloat16().contiguous()
    pos,cs=m.position(X[:1].cuda())
    data=[];mem=[]
    for i in range(m.cfg.num_hidden_layers):
        layer=m.layer(i);att=layer.self_attn
        sample=[]
        for j,Z in enumerate(X.split(2)):
            x=Z.cuda();u=layer.input_layernorm(x)
            q,K,V,_=components(att,u,cs)
            if i==m.cfg.num_hidden_layers//2 and j==0:
                b=att.k_proj.bias
                b=K.new_zeros(1,m.h,1,128) if b is None else b.view(1,m.h,1,128).float()
                P=prekeys(att,u)[:1,:,64:128].contiguous()
                one=tuple(torch.cat((z[:,64:128],z[:,64:65]),1) for z in cs)
                mem=budget(P,q[:1,:,:,64:128].contiguous(),V[:1,:,64:128].contiguous(),one,b,H,i)
            G=groups(K)
            if j<2:
                y=G.sort(-1).values
                width=y[...,-1:]-y[...,:1]
                sample.append(((y[...,1:-1]-y[...,:1])/width.clamp_min(1e-20))[width.squeeze(-1)>0].flatten())
                if j==1:
                    cdf=torch.cat(sample).double().sort().values
                    first=F.pad(cdf.cumsum(0),(1,0))
            else:
                arr=score(G,cdf,first)
                for k0,z in enumerate(torch.stack(list(arr.values()),-1).tolist()):
                    data.append(dict(layer=i,unit=2*(j-2)+k0,**dict(zip(arr,z))))
            Z.copy_(layer(x,position_ids=pos,position_embeddings=cs))
        if i%4==0:print(i,flush=True)
    dest=Path('measure36')
    dest.mkdir(exist_ok=True)
    save(dest/(tag+'_screen.csv'),data)
    save(dest/(tag+'_allocation.csv'),mem)
    print('DONE',tag,flush=True)
if __name__=='__main__':run(*sys.argv[1].split('=',1))
