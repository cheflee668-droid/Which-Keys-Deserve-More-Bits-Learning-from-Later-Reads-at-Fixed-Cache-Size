"""Past-only proxy compared with an unseen block, plus physical writes on actual activations."""
from vpack32 import *
import long29,random
import latency24 as L
import speed28
def timewrites(tag,i,P,Q,V,b,cs,H):
    long29.setup(tag)
    d=long29.d
    specs=d.bands(tag,i,5.5,128,128)
    plan=[('r',torch.arange(P.size(1),device=P.device),9)]
    def run(mode):
        if mode=='D64':
            vals=d.Kern.quantize_value_int2(V.bfloat16(),64)
            keys=[d.Kern.pack_pair_labels(d.Kern.quantize_pair_labels(P.bfloat16(),h,l,t,c,2**z,False),z,64) for z,h,l,t,c in specs]
            return list(vals)+keys
        K=encode(P,b,Q,cs,'Odds' if mode in ('Joint','vRank') else mode,False)
        if mode in ('Joint','vRank'):vc,vm,_=vpack(P,Q,cs,V,H,mode)
        else:vc,vm=L.encode(V,plan,H)[0]
        return [K,vc,vm]
    modes=['Joint','Odds','vRank','MSE','sinkK','D64']
    s=torch.cuda.Stream();s.wait_stream(torch.cuda.current_stream())
    times=[];rng=random.Random(3219)
    with torch.cuda.stream(s):
        graphs={}
        for name in modes:
            for _ in range(4):ref=run(name)
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=s):out=run(name)
            graph.replay()
            assert all(torch.equal(a.contiguous().view(torch.uint8),z.contiguous().view(torch.uint8)) for a,z in zip(ref,out))
            graphs[name]=(graph,out)
        for j in range(-1,10):
            rng.shuffle(modes)
            for name in modes:
                start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(30):graphs[name][0].replay()
                end.record();end.synchronize()
                if j>=0:times.append(dict(model=tag,layer=i,mode=name,index=j,per_us=1000*start.elapsed_time(end)/30,bytes=sum(x.nbytes for x in graphs[name][1])))
    save(g.D/f'{tag}_write32.csv',times)
@torch.inference_mode()
def job(tag,path):
    g.settings();m=Checkpoint(path);H=k.matrix(m)
    ids=m.ids('validation',512,8,0)
    x=m.param(m.root+'embed_tokens.weight')[ids].bfloat16().cuda()
    pos,cs=m.position(x)
    out=[]
    for i in range(m.cfg.num_hidden_layers):
        l=m.layer(i);att=l.self_attn;u=l.input_layernorm(x)
        q,key0,v,_=components(att,u,cs)
        P=prekeys(att,u)
        bias=att.k_proj.bias
        b=torch.zeros(1,m.h,1,128,device='cuda') if bias is None else bias.view(1,-1,1,128).float()
        chunks=slice(64,448)
        PP=P[:,:,chunks]
        current=q[:,:,:,chunks]
        use,f,alt,_=decision(PP,b,current,cs,'Odds',64)
        raw=PP.unflatten(2,(-1,64)).transpose(-1,-2)
        delta=(raw-f.bfloat16().float()).square()-(raw-alt.bfloat16().float()).square()
        de=(raw-f.bfloat16().float()).square().mean(-1,True)
        rank=de.argsort(dim=-2,stable=True,descending=True).argsort(-2)<use.sum(-2,True)
        assert torch.equal(rank.sum(-2),use.sum(-2))
        proxy=rotprobe(current,tuple(z[:,64:65,None,:] for z in cs))
        future=q[:,:,:,128:]
        sub=tuple(z[:,chunks] for z in cs)
        z0=rotate(PP.bfloat16(),sub).float()
        w=probe(proxy,z0).softmax(-1).square().mean(-2)
        val=v[:,:,chunks]@H
        _,flag,_=trade32.routes(P,q,cs,v@H,'Joint')
        flag=flag[:,:,chunks].reshape(len(ids),m.h,-1,64)
        Pnext=probe(future,z0).softmax(-1)
        def average(z):return z.flatten(1).mean(-1)
        def share(t):return average((Pnext*t.unsqueeze(-2)).sum(-1))
        values=dict(rate=average(use.float()),mserate=average((delta.sum(-1)>0).float()),high=share(flag==2),low=share(flag==0))
        for rule,t in [('anchor',torch.zeros_like(use)),('odds',use),('rank',rank),('mse',delta.sum(-1,True)>0)]:
            rec=rotate(reassemble(torch.where(t,alt,f)),sub).float()
            for kind,query in [('proxy',proxy),('future',future)]:
                logp=probe(query,z0).log_softmax(-1)
                logq=probe(query,rec).log_softmax(-1)
                values[rule+kind]=average((logp.exp()*(logp-logq)).sum(-1))*1000
        for j,record in enumerate(torch.stack(list(values.values()),1).tolist()):out.append(dict(layer=i,item=j,**dict(zip(values,record))))
        if i==m.cfg.num_hidden_layers//2:
            one=tuple(torch.cat((z[:,64:128],z[:,64:65]),1) for z in cs)
            timewrites(tag,i,P[:1,:,64:128].contiguous(),q[:1,:,:,64:128].contiguous(),v[:1,:,64:128].contiguous(),b,one,H)
        x=l(x,position_ids=pos,position_embeddings=cs)
        if i%8==0:g.log(i)
        del l,att
    save(g.D/f'{tag}_future32.csv',out)
    g.log('DONE',tag)
if __name__=='__main__':job(*sys.argv[1].split('=',1))
