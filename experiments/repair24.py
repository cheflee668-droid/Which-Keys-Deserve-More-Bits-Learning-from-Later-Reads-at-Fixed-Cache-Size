"""A precision intervention. Precompute static centers from the original W16 native keys only."""
from controls24 import *
import controls24 as c
from model21 import Standard,components
from collections import defaultdict
def centered(K,mu):
    v=g.groups(K-mu,True)
    y=endpoints(v,1.,'e4')
    return (g.restore(y,True)+mu).bfloat16().float()
@torch.inference_mode()
def collect(tag,path):
    g.settings();m=Standard(path)
    E=m.param(m.root+'embed_tokens.weight')
    sources=[('wiki',m.ids('validation',2048,16,12288))]
    sources.extend((y,m.ids(ds,32768,6,0)[:,2048:4096]) for ds,y in [('test','heldwiki'),('worked','heldgsm')])
    batches=[(s,E[q].bfloat16()) for s,z in sources for q in z.split(2)]
    pos,cs=m.position(batches[0][1][:1].cuda())
    output=[];centers=[]
    for i in range(m.cfg.num_hidden_layers):
        l=m.layer(i)
        reads=[]
        for ds,st in batches:
            x=st.cuda()
            q,K,V,_=components(l.self_attn,l.input_layernorm(x),cs)
            reads.append((ds,q[...,95::32,:].contiguous(),K.contiguous()))
            st.copy_(l(x,position_ids=pos,position_embeddings=cs))
            del q,K,V,x
        mean=torch.stack([K.mean((0,2)) for ds,q,K in reads if ds=='wiki']).mean(0).half()
        centers.append(mean.cpu())
        mu=mean[None,:,None].float()
        for j,(ds,q,K) in enumerate(reads):
            if ds=='wiki':continue
            ids=torch.arange(95,K.size(2),32,device='cuda')
            idx=torch.arange(K.size(2),device='cuda')[None]
            prefix=ids[:,None]//64*64>idx
            Q=q*128**-.5
            z=(Q@K.mT.unsqueeze(2)).masked_fill(ids[:,None]<idx,-torch.inf)
            zv=z.double()
            Z=zv.unflatten(-1,(-1,64)).logsumexp(-1)
            p=zv.softmax(-1)
            mass=p.unflatten(-1,(-1,64)).sum(-1)
            def red(x):return x.double().flatten(2).sum(-1)
            def metric(y):
                e=((Q@(y-K).mT.unsqueeze(2))*prefix).double()
                u=zv+e
                D=(u.logsumexp(-1)-zv.logsumexp(-1))-(e*p).sum(-1)
                delta=(u.unflatten(-1,(-1,64)).logsumexp(-1)-Z).nan_to_num(0.)
                return red(D),red((mass*delta).sum(-1)-(e*p).sum(-1))
            v=g.groups(K,True)
            a,b=torch.aminmax(v.unflatten(-1,(2,32)),dim=-1)
            def rnd(t):return t.clamp(-448,448).to(torch.float8_e4m3fn).float()
            merged=(a!=b)&(rnd(a)==rnd(b))
            mask=g.restore(merged.unsqueeze(-1).expand(*merged.shape,32).flatten(-2).contiguous(),True)
            raw=g.restore(endpoints(v,1.,'e4'),True).bfloat16().float()
            cen=centered(K,mu)
            exact=g.restore(endpoints(v,1.,'half'),True).bfloat16().float()
            item={'merges':red(merged[:,:,:,:-1])}
            for name,x in [('orig',raw),('merged',torch.where(mask,cen,raw)),('other',torch.where(mask,raw,cen)),('both',cen),('half',exact)]:
                item['D'+name],item['W'+name]=metric(x)
            serial=torch.stack(list(item.values()),-1).cpu().tolist()
            for u,b in enumerate(serial):
                for h,t0 in enumerate(b):
                    output.append(dict(layer=i,head=h,source=ds,segment=2*j+u,**dict(zip(item,t0))))
        del reads,l
        if i%4==3:g.log('center',tag,i+1,torch.cuda.max_memory_allocated()//1048576)
    k.record(g.D/(tag+'_repair24.csv'),output)
    g.log('DONE repair',tag)
if __name__=='__main__':collect(*sys.argv[1].split('=',1))
