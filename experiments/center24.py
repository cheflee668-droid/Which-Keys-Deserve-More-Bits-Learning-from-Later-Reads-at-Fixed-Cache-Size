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
            ids=torch.arange(95,K.size(2),32,device='cuda')
            idx=torch.arange(K.size(2),device='cuda')[None]
            prefix=ids[:,None]//64*64>idx
            Q=q*128**-.5
            z=(Q@K.mT.unsqueeze(2)).masked_fill(ids[:,None]<idx,-torch.inf)
            p=z.softmax(-1);base=z.logsumexp(-1)
            def red(x):return x.double().flatten(2).sum(-1)
            def loss(y):
                u=(Q@(y-K).mT.unsqueeze(2))*prefix
                return red((z+u).logsumexp(-1)-base-(p*u).sum(-1))
            v=g.groups(K,True)
            item={}
            def half(v,code):
                return g.restore(endpoints(v,1.,code),True).bfloat16().float()
            item['center']=loss(centered(K,mu))
            item['base']=loss(half(v,'e4'))
            item['short16']=loss(half(v,'half'))
            item['long16']=loss(g.restore(endpoints(v,1.,'half',False),True).bfloat16().float())
            item['long8']=loss(g.restore(endpoints(v,1.,'e4',False),True).bfloat16().float())
            item['center5']=loss((g.restore(endpoints(g.groups(K-mu,True),1.,'e5'),True)+mu).bfloat16().float())
            # Store only aggregate diagnostics, never the vectors.
            for name,u in [('orig',v),('resid',g.groups(K-mu,True))]:
                t0=u[:,:,:,:-1].unflatten(-1,(2,32))
                a,b=torch.aminmax(t0,dim=-1)
                def rnd(t):return t.clamp(-448,448).to(torch.float8_e4m3fn).float()
                item[name+'_over']=red((a.abs()>448).int()+(b.abs()>448).int())
                item[name+'_err']=red((rnd(a)-a).square()+(rnd(b)-b).square())
                item[name+'_collapse']=red((a!=b)&(rnd(a)==rnd(b)))
                item[name+'_fields']=red(torch.ones_like(a)*2)
            serial=torch.stack(list(item.values()),-1).cpu().tolist()
            for u,b in enumerate(serial):
                for h,t0 in enumerate(b):
                    output.append(dict(layer=i,head=h,source=ds,segment=2*j+u,**dict(zip(item,t0))))
        del reads,l
        if i%4==3:g.log('center',tag,i+1,torch.cuda.max_memory_allocated()//1048576)
    torch.save(torch.stack(centers),g.D/(tag+'_static24.pt'))
    k.record(g.D/(tag+'_center24.csv'),output)
    g.log('DONE center',tag)
def extended(rows):
    c.TAG=TAG
    P=plans(rows)
    ref=P['fit16']
    valid=pool(rows,lambda x:train(x,'16'))
    err=defaultdict(float)
    for r in read(g.D/(TAG+'_center24.csv')):
        if r['source']=='wiki':err[int(r['layer']),int(r['head']),'k']+=float(r['center'])
    for key,base in [('center','split'),('hom','tr')]:
        P[key]={h:'tz' if h[2]=='k' and a=='t9' else a for h,a in P[base].items()}
    P['new']={h:('tz' if h[2]=='k' and err[h]<valid[h][a[0]]['d'+a[1]] else a) for h,a in ref.items()}
    return P
def configure(plan,i,side,h):
    if plan is None:return []
    a=[plan[i,j,side] for j in range(h)]
    return (i,a) if 'tz' in a else make(plan,i,side,h)
def decode(x,acts,H):
    if isinstance(acts,tuple) and isinstance(acts[0],int):
        i,actions=acts
        out=torch.empty_like(x)
        for a in sorted(set(actions)):
            idx=torch.tensor([j for j,s in enumerate(actions) if s==a],device='cuda')
            u=x.index_select(1,idx)
            y=centered(u,centers[i].index_select(0,idx)[None,:,None,:]) if a=='tz' else next(g.apply(u,a[0],H,[int(a[1])]))
            out.index_copy_(1,idx,y)
        return out
    return rec(x,acts,H)
if __name__=='__main__':
    TAG,path=sys.argv[1].split('=',1)
    if sys.argv[2]=='collect':collect(TAG,path)
    else:
        centers=torch.load(g.D/(TAG+'_static24.pt'),map_location='cpu',weights_only=True).cuda().float()
        e.compile_map=configure;e.rec=decode;e.getplans=extended
        e.run(TAG,path,sys.argv[2],'origin24',sys.argv[3:])
