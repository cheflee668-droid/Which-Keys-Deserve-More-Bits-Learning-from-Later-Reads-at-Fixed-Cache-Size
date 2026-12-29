"""Common eager reconstruction path, no paging. End to end resident prefill + codec + greedy decode."""
from matched41 import *
import read43, long29, random, gc, time, csv
from pack38 import pairmap
from origin25 import save
from pathlib import Path
from torch.nn.attention import SDPBackend,sdpa_kernel
from bench39 import official
import kivi39
def make_kivi(x,v):
    # use the same packed history and dequantization as the KIVI reference evaluation
    return kivi39.encode(x,True).bfloat16(), kivi39.encode(v,False).bfloat16()
def clock():
    torch.cuda.synchronize()
    return time.perf_counter()
@torch.inference_mode()
def benchmark(tag,path):
    g.settings();m=Checkpoint(path);H=k.matrix(m)
    layers=[m.layer(i) for i in range(m.cfg.num_hidden_layers)]
    E=m.param(m.root+'embed_tokens.weight').bfloat16().cuda()
    head=m.head();norm=k.weights(m)
    orig=[l.self_attn.forward for l in layers]
    h=m.h;G=m.g;D=len(layers)
    widths=A.loadplan(tag)['Mass']
    paired=[pairmap(t) for t in widths];equal=pairmap(torch.full_like(widths[0],2))
    maps=read43.load(tag)
    info=torch.load(out/(tag+'_chan41.pt'),map_location='cpu',weights_only=True)
    bits=torch.load(out/(tag+'_alloc41.pt'),map_location='cpu',weights_only=True)
    chan=[cminit(m.cfg,info,i,True) for i in range(D)]
    aa=[mod41(m,l.self_attn,i,tag,bits) for i,l in enumerate(layers)]
    long29.setup(tag);d=long29.d
    saved={i:d.bands(tag,i,5.5,128,128) for i in range(D)}
    d.bands=lambda model,i,target,dim,r:saved[i]
    modes=['BF','First','Paired','Pool','KIVI','D64','ChanMix','MixKVQ','AATC']
    rng=random.Random(43150)
    dest=Path('measure43')/(tag+'_runtime43.csv')
    rows=[];g.log('weights ready',torch.cuda.memory_allocated()/2**20)
    for T in [512,8064]:
        mx=mxinit(m.cfg,T=T);mx2=mxinit(m.cfg,2,14,T) if T>512 else None
        small=(520*D+15875)//15876
        steps=32
        ids=m.ids('test',T+steps,1,81920 if T==512 else 123000).cuda()
        pos,cs=m.position(torch.zeros((1,T+steps,1),device='cuda',dtype=torch.bfloat16));assert cs[0].dtype==torch.bfloat16;sub=tuple(c[:,:T] for c in cs)
        slots=torch.empty((D,2,1,h,T+steps,128),device='cuda',dtype=torch.bfloat16)
        histories=[None]*D
        def layer_fn(i):
            att=layers[i].self_attn
            def fn(hidden_states,position_embeddings,**kw):
                q,K,V,_=components(att,hidden_states,position_embeddings)
                if prefill:
                    stash = hidden_states if name in ('First','Paired','Pool','D64','AATC') else None
                    rq = q.bfloat16() if name=='MixKVQ' else None
                    histories[i]=(stash,rq,K.bfloat16(),V.bfloat16())
                    y=F.scaled_dot_product_attention(q.flatten(1,2).bfloat16(),K.bfloat16(),V.bfloat16(),is_causal=True,enable_gqa=True)
                else:
                    kk,vv=slots[i].unbind()
                    kk[:,:,j:j+1]=K;vv[:,:,j:j+1]=V
                    y=F.scaled_dot_product_attention(q.flatten(1,2).bfloat16(),kk[:,:,:j+1],vv[:,:,:j+1],enable_gqa=True)
                return att.o_proj(y.transpose(1,2).flatten(2)),None
            return fn
        for i,l in enumerate(layers):l.self_attn.forward=layer_fn(i)
        for trial in range(-1,5):
            rng.shuffle(modes)
            for name in modes:
                prefill=True
                torch.cuda.reset_peak_memory_stats()
                t=clock()
                x=E[ids[:,:T]]
                for layer in layers:x=layer(x,position_ids=pos[:,:T],position_embeddings=sub)
                start=k.final_logits(x[:,-1],m,norm,head).argmax(-1,keepdim=True)
                t1=clock()
                for i,(hidden,q,K,V) in enumerate(histories):
                    att=layers[i].self_attn
                    K,V=K.float(),V.float()
                    if q is not None:q=q.float()
                    if name=='BF':a,b=K,V
                    elif name=='ChanMix':a,b=cmround(chan[i][0],K),cmround(chan[i][1],V)
                    elif name=='MixKVQ':
                        a,b=mxround(mx2,q,K,V,2) if T>512 and i<D-small else mxround(mx,q,K,V)
                    elif name=='AATC':a,b,_=aarogram(aa[i],att,hidden,sub)
                    elif name=='KIVI':a,b=make_kivi(K,V)
                    else:
                        P=prekeys(att,hidden);bias=A.shift0(P,att)
                        if name=='D64':
                            d.current=i;d.before=P.bfloat16();d.rope=sub
                            a=d.defect_keys(tag,T,5.5);b=d.defect_values(V,64)
                        else:
                            if name=='Pool':
                                a=read43.encoded(P,bias,maps['Pool2'][i],True)
                            else:
                                link=paired[i] if name=='Paired' else equal
                                buf=pack.slow(P,bias,link,True)
                                a=pack.unpack38(buf,bias,link,True)
                            a=rotate(a,sub);b=packed_value(V,H)
                    slots[i,0,:,:,:T]=a;slots[i,1,:,:,:T]=b
                    histories[i]=None
                t2=clock()
                prefill=False
                tok=start
                sequence=[]
                for j in range(T,T+steps):
                    x=E[tok]
                    nxt=tuple(c[:,j:j+1] for c in cs)
                    for l in layers:x=l(x,position_ids=pos[:,j:j+1],position_embeddings=nxt)
                    logits=k.final_logits(x[:,0],m,norm,head)
                    tok=logits.argmax(-1,keepdim=True)
                    sequence.append(tok)
                t3=clock()
                assert logits.isfinite().all()
                digest=hashlib.sha256(torch.cat(sequence).cpu().numpy().tobytes()).hexdigest()
                g.log('latency',T,trial,name,round(t3-t,3))
                if trial>=0:
                    rows.append(dict(model=tag,T=T,method=name,trial=trial,prefill=t1-t,roundtrip=t2-t1,decode=t3-t2,total=t3-t,steps=steps,peak=torch.cuda.max_memory_allocated(),digest=digest))
                    save(dest.with_suffix('.progress'),rows)
        del slots,histories
    dest.with_suffix('.progress').replace(dest)
    print('DONE',tag)
if __name__=='__main__':benchmark(*sys.argv[1].split('=',1))
