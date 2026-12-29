from pack38 import *
import kivi39,hpack39
import random,long29,os
@torch.inference_mode()
def timing(tag,path):
    g.settings();m=Checkpoint(path)
    H=k.matrix(m)
    ids=m.ids('validation',512,1,0)
    X=m.param(m.root+'embed_tokens.weight')[ids].bfloat16().cuda()
    pos,cs=m.position(X)
    nm=m.cfg.num_hidden_layers//2
    for i in range(nm+1):
        l=m.layer(i)
        if i<nm:X=l(X,position_ids=pos,position_embeddings=cs);del l
    att=l.self_attn;X=l.input_layernorm(X)
    q,K,V,_=components(att,X,cs)
    P=prekeys(att,X)
    b=A.shift0(P,att).contiguous()
    layouts=A.loadplan(tag)
    chosen=layouts["Mass"][i]
    table0=pairmap(chosen)
    equal=pairmap(torch.full_like(chosen,2))
    lut=torch.arange(256,device='cuda').byte().view(torch.float8_e4m3fn).float()
    errors=[]
    for start in range(0,512,64):
        p=P[:,:,start:start+64].contiguous()
        for lk in [equal,table0]:
            mix=lk is table0
            standard=slow(p,b,lk,False)
            actual=fast(p,b,lk,lut,mix)
            err=(unpack38(standard,b,lk,False).float()-unpack38(actual,b,lk,False).float())
            errors.append((err.abs().max().item(),int((err!=0).sum())))
    g.log('fast check max / count',max(t[0] for t in errors),sum(t[1] for t in errors))
    exact=A.reconstruct(P,b,chosen)
    reference=unpack38(slow(P,b,table0,True),b,table0)
    assert torch.equal(reference,exact),float((reference-exact).abs().max())
    q=q[:,:,:,64:128].contiguous()
    P=P[:,:,64:128].contiguous()
    V=V[:,:,64:128].contiguous()
    cs=tuple(torch.cat((z[:,64:128],z[:,64:65]),1) for z in cs)
    plan=[('r',torch.arange(m.h,device='cuda'),9)]
    long29.setup(tag);d=long29.d
    bands=d.bands(tag,i,5.5,128,128)
    encodedK=K[:,:,64:128].bfloat16().contiguous()
    def run(mode):
        if mode=='HQQ':return list(hpack39.both(encodedK,V))
        if mode=='KIVI':
            return [*kivi39.pack(encodedK.transpose(-2,-1).contiguous().half(),64,2),*kivi39.pack(V.half(),64,2)]
        if mode=='D64':
            vals=d.Kern.quantize_value_int2(V.bfloat16(),64)
            keys=[d.Kern.pack_pair_labels(d.Kern.quantize_pair_labels(P.bfloat16(),h,l,t,c,2**z,False),z,64) for z,h,l,t,c in bands]
            return list(vals)+keys
        if mode in ('First','Mass'):
            kc=fast(P,b,table0 if mode=='Mass' else equal,lut,mode=='Mass')
        else:kc=encode(P,b,q,cs,'Odds' if mode=='Joint' else mode,False)
        if mode=='Joint':vc,vm,_=vpack(P,q,cs,V,H,mode)
        else:vc,vm=L.encode(V,plan,H)[0]
        return [kc,vc,vm]
    modes=['First','Mass','D64','KIVI','HQQ']
    s=torch.cuda.Stream();s.wait_stream(torch.cuda.current_stream())
    times=[];rng=random.Random(3841)
    with torch.cuda.stream(s):
        graphs={};peaks={}
        for name in modes:
            for _ in range(3):run(name)
            torch.cuda.synchronize()
            before=torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            ref=run(name)
            peaks[name]=torch.cuda.max_memory_allocated()-before
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=s):out=run(name)
            graph.replay()
            assert all(torch.equal(a.reshape(-1).contiguous().view(torch.uint8),z.reshape(-1).contiguous().view(torch.uint8)) for a,z in zip(ref,out))
            graphs[name]=(graph,out)
        for j in range(-1,12):
            rng.shuffle(modes)
            for name in modes:
                start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(20):graphs[name][0].replay()
                end.record();end.synchronize()
                if j>=0:times.append(dict(model=tag,layer=i,mode=name,index=j,per_us=1000*start.elapsed_time(end)/20,bytes=sum(x.nbytes for x in graphs[name][1]),peak=peaks[name],querybytes=q.numel()*2 if name in ['Odds','Joint'] else 0,link=table0.numel() if name=='Mass' else 0,err=max(t[0] for t in errors),mismatch=sum(t[1] for t in errors)))
    save(g.D/'measure39'/f'{tag}_write39.csv',times)
    g.log('DONE',tag)
if __name__=='__main__':timing(*sys.argv[1].split('=',1))
