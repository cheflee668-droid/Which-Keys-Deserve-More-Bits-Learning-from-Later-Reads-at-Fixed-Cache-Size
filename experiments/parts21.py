"""Held-out block-offset relaxation and value-error cancellation on native trajectories."""
from replay21 import *
def measure(i,j,ds,l,x,cs,H,plans):
    z1=l.input_layernorm(x)
    q,K,V,_=components(l.self_attn,z1,cs)
    b,h,T,d=K.shape
    ids=torch.arange(95,T,32,device=x.device)
    idx=torch.arange(T,device=x.device)[None]
    prefix=ids[:,None]//64*64>idx
    Q=q.index_select(-2,ids)*d**-.5
    z=(Q@K.mT.unsqueeze(2)).masked_fill(ids[:,None]<idx,-torch.inf).double()
    p=z.softmax(-1)
    w=(p*prefix).float()
    base=z.logsumexp(-1)
    Z=z.unflatten(-1,(-1,64)).logsumexp(-1)
    prob=p.unflatten(-1,(-1,64)).sum(-1)
    def score(k):
        e=((Q@(k-K).mT.unsqueeze(2))*prefix).double()
        Zp=(z+e).unflatten(-1,(-1,64)).logsumexp(-1)
        shift=(Zp-Z).nan_to_num(0.)
        full=(z+e).logsumexp(-1)-base
        between=full-(shift*prob).sum(-1)
        within=(shift*prob).sum(-1)-(e*p).sum(-1)
        return full-(e*p).sum(-1),between,within
    def red(v):return v.double().flatten(2).sum(-1)
    low=[]
    for a,y in enumerate(g.apply(K,'t',H,range(10))):
        k1,k2,k3=score(y)
        if a!=9:low.append(k3)
        else:
            minimum=torch.stack(low,0).amin(0)
            strict=k1+1.e-8<minimum
            shape=k1
            out={'floor':red(minimum),'time_two':red(k1),'strict':red(strict),'seen':red(torch.ones_like(shape)),'margin':red((minimum-k1).clamp_min(0.))}
    for tag in ('mse16','fit16','end16'):
        k0,v0=[rec(v,compile_map(plans[tag],i,s,h),H).bfloat16().float() for s,v in [('k',K),('v',V)]]
        a,c,e=score(k0)
        assert float(c.min())>=-1.e-8 and float(e.min())>=-1.e-8
        u=v0-V
        err=(w@u.unsqueeze(2)).square().sum(-1)
        diag=(w.square()@u.square().sum(-1).unsqueeze(2).unsqueeze(-1)).squeeze(-1)
        out.update({tag+'_'+key:red(v) for key,v in zip(['kl','across','within','error','diag'],[a,c,e,err,diag])})
    rows=torch.stack(list(out.values()),-1).cpu().tolist()
    for m,heads in enumerate(rows):
        for u,data in enumerate(heads):
            yield dict(layer=i,head=u,domain=ds,segment=j+m,**dict(zip(out.keys(),data)))
@torch.inference_mode()
def runparts(tag,path):
    g.settings()
    m=Standard(path);H=k.matrix(m)
    cal=read(g.D/(tag+'_cal21.csv'));plans=getplans(cal)
    src=[(y,m.ids(ds,32768,6,0)[:,2048:4096]) for ds,y in [('test','heldwiki'),('worked','heldgsm')]]
    E=m.param(m.root+'embed_tokens.weight')
    data=[(ds,2*j,E[t].bfloat16()) for ds,s in src for j,t in enumerate(s.split(2))]
    pos,cs=m.position(data[0][2][:1].cuda())
    rows=[]
    for i in range(m.cfg.num_hidden_layers):
        l=m.layer(i)
        for ds,j,x in data:
            y=x.cuda()
            rows.extend(measure(i,j,ds,l,y,cs,H,plans))
            x.copy_(l(y,position_ids=pos,position_embeddings=cs));del y
        del l
        if i%8==0:g.log('parts',tag,i,len(rows),torch.cuda.max_memory_allocated()//1048576)
    k.record(g.D/f'{tag}_parts21.csv',rows)
    g.log('DONE parts',tag)
if __name__=='__main__':runparts(*sys.argv[1].split('=',1))
