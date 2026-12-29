"""Resident BF16 decoder. Stage prompts once, materialize one history format at a time."""
from bench39 import *
from bench39 import _partial,_reduce,_direct
from peak42 import tight
from origin25 import save
from score40 import value
from pathlib import Path
@torch.inference_mode()
def bench(tag,path):
    g.settings();m=Checkpoint(path)
    assert tag in ('ll','mis') and m.h==8 and m.g==4
    layers=[m.layer(i) for i in range(32)]
    E=m.param(m.root+'embed_tokens.weight').bfloat16().cuda()
    head=m.head();norm=k.weights(m);H=k.matrix(m)
    weights=sum(x.nbytes for l in layers for x in l.parameters())+E.nbytes+head.nbytes+norm.nbytes
    capacity=torch.cuda.get_device_properties(0).total_memory
    h,G=m.h,m.g;N=127;T=8192;n=N*64
    ids=m.ids('test',T,12,0).cuda()
    pos,cs=m.position(torch.zeros((1,T,1),device='cuda',dtype=torch.bfloat16));assert cs[0].dtype==torch.bfloat16 and float(cs[1].float().abs().mean())>.1;cs=tuple(v.contiguous() for v in cs)
    sub=tuple(u[:,:n] for u in cs)
    lut=torch.arange(256,device='cuda').byte().view(torch.float8_e4m3fn).float()
    plan=A.loadplan(tag)['Mass']
    one=[pk.pairmap(pl) for pl in plan]
    zero=torch.zeros((1,h,1,128),device='cuda')
    # Store one reference slice per method for an independent SDPA check.
    methods=['BF','First','Mass','KIVI']
    archive={method:[[] for _ in layers] for method in methods}
    check={}
    def stage():
        for b in range(12):
            x=E[ids[b:b+1,:n]]
            for i,l in enumerate(layers):
                att=l.self_attn
                U=l.input_layernorm(x)
                P=prekeys(att,U)
                K=rotate(P.bfloat16(),sub).bfloat16().contiguous()
                V=att.v_proj(U).view(1,n,h,128).transpose(1,2).contiguous()
                if b<4:archive['BF'][i].append((K.cpu(),V.cpu()))
                data=official(K,V)
                archive['KIVI'][i].append(tuple(t.cpu() for t in data))
                if b==0 and i in (0,16):
                    check['KIVI',i]=(kivi39.encode(K,True).bfloat16().cpu(),kivi39.encode(V,False).bfloat16().cpu())
                vc,vm=tight(V.float(),H,lut)
                vc0=vc.cpu();vm0=vm.cpu()
                for name in ('First','Mass'):
                    link=one[i] if name=='Mass' else pk.pairmap(torch.full_like(plan[i],2))
                    kc=pk.slow(P,zero,link,True)
                    archive[name][i].append((kc.cpu(),vc0,vm0))
                    if b==0 and i in (0,16):
                        restored=rotate(pk.unpack38(kc,zero,link),sub)
                        vref=value(V.float(),'F',H).bfloat16()
                        check[name,i]=(restored.cpu(),vref.cpu())
                x=l(x,position_ids=pos[:,:n],position_embeddings=sub)
            g.log('staged',b,weights,capacity)
    stage()
    assert weights+12*32*2*h*T*128*2>capacity
    dest=g.D/'measure43'/f'{tag}_bench43.csv'
    rows=[]
    def run(B,method):
        cap=32*B*h*n*128*(4 if method=='BF' else 5/8)
        links=[z.repeat(B,1) for z in one] if method=='Mass' else None
        bias=zero.expand(B,-1,-1,-1).contiguous()
        stored=[]
        for i,l in enumerate(layers):
            data=tuple(torch.cat(t,0).to('cuda') for t in zip(*archive[method][i][:B]))
            if method=='BF':data=tuple(F.pad(t,(0,0,0,64)) for t in data)
            stored.append(data)
        measured=sum(t.nbytes for p in stored for t in p)
        assert measured==cap+(B*32*h*64*128*4 if method=='BF' else 0),(measured,cap)
        tmp=torch.empty((B*h*G,N+1,128),device='cuda')
        lse=torch.empty((B*h*G,N+1),device='cuda')
        out=torch.empty((B,h*G,1,128),device='cuda');tail=torch.empty_like(out)
        if method!='BF':
            live=torch.zeros((32,2,B,h,64,128),device='cuda',dtype=torch.bfloat16)
            pending=torch.zeros_like(live[:,0]) if method!='KIVI' else None
        sealed=[None]*32
        referr=0.
        start_id=ids[:B,n:n+1]
        mu=bias
        first_link=pk.pairmap(torch.full_like(plan[0],2)).repeat(B,1)
        original=[]
        for i,l in enumerate(layers):
            original.append(l.self_attn.forward)
            def fn(hidden_states,position_embeddings,ii=i,**kw):
                nonlocal referr
                att=layers[ii].self_attn
                q=rotate(att.q_proj(hidden_states).view(B,1,32,128).transpose(1,2),position_embeddings).contiguous()
                u=att.k_proj(hidden_states).view(B,1,h,128).transpose(1,2)
                x=rotate(u,position_embeddings)
                v=att.v_proj(hidden_states).view(B,1,h,128).transpose(1,2)
                if method=='BF':
                    a,b=stored[ii]
                    a[:,:,n+j:n+j+1]=x;b[:,:,n+j:n+j+1]=v
                    y=F.scaled_dot_product_attention(q,a[:,:,:n+j+1],b[:,:,:n+j+1],enable_gqa=True)
                else:
                    xt,vt=live[ii].unbind(0)
                    xt[:,:,j:j+1]=x;vt[:,:,j:j+1]=v
                    if method=='KIVI':
                        _direct[(B*h,N+1)](q,*stored[ii],xt,vt,tmp,lse,j+1,N,G,num_warps=4,num_stages=1,enable_fp_fusion=False)
                        _reduce[(B*h*G,)](tmp,lse,out,tail,N+1)
                        y=(out+tail).bfloat16()
                        if j==63:sealed[ii]=official(xt,vt)
                    else:
                        pending[ii,:,:,j:j+1]=u
                        lk=links[ii] if method=='Mass' else first_link
                        kc,vc,vm=stored[ii]
                        _partial[(B*h,N+1)](q,kc,lk,vc,vm,lut,H,mu,xt,vt,tmp,lse,cs[0],cs[1],j+1,N,G,True,True,False,False,method=='Mass',num_warps=4,num_stages=1,enable_fp_fusion=False)
                        _reduce[(B*h*G,)](tmp,lse,out,tail,N+1)
                        y=(out.flatten(0,2)@H.T+tail.flatten(0,2)).view_as(q).bfloat16()
                        if j==63:
                            sealed[ii]=(pk.fast(pending[ii].float(),bias,lk,lut,method=='Mass'),*tight(vt.float(),H,lut))
                    if cycle<0 and j==0 and ii in (0,16):
                        kk,vv=(t.cuda() for t in check[method,ii])
                        ref=F.scaled_dot_product_attention(q[:1],torch.cat([kk,x[:1]],2),torch.cat([vv,v[:1]],2),enable_gqa=True)
                        err=float((y[:1].float()-ref.float()).norm()/ref.float().norm())
                        assert err<.04,(method,err)
                        referr=max(err,referr)
                return att.o_proj(y.transpose(1,2).flatten(2)),None
            l.self_attn.forward=fn
        try:
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                for cycle in range(-1,5):
                    tok=start_id
                    for i in range(32):sealed[i]=None
                    torch.cuda.synchronize()
                    before=torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    start=time.perf_counter()
                    for j in range(64):
                        cur=E[tok]
                        for l in layers:cur=l(cur,position_ids=pos[:,n+j:n+j+1],position_embeddings=tuple(u[:,n+j:n+j+1] for u in cs))
                        logits=k.final_logits(cur[:,0],m,norm,head)
                        tok=logits.argmax(-1,keepdim=True)
                    torch.cuda.synchronize();elapsed=time.perf_counter()-start
                    peak=torch.cuda.max_memory_allocated()
                    assert torch.isfinite(logits).all()
                    outbytes=0 if method=='BF' else sum(t.nbytes for rec in sealed for t in rec)
                    assert outbytes+measured==int(32*B*h*T*128*(4 if method=='BF' else 5/8))
                    g.log('round',B,method,cycle,round(64*B/elapsed,2),peak//1048576)
                    if cycle>=0:
                        rows.append(dict(model=tag,batch=B,method=method,trial=cycle,n=B*64,sec=elapsed,rate=B*64/elapsed,peak=peak,before=before,payload=measured+outbytes,device=capacity,weights=weights,rel=referr,hash=hashlib.sha256(str(tok.tolist()).encode()).hexdigest()))
                        save(dest.with_suffix('.progress'),rows)
        finally:
            for l,a in zip(layers,original):l.self_attn.forward=a
    for B in (1,4,12):
        for method in (methods if B<12 else methods[1:]):
            gc.collect();torch.cuda.empty_cache()
            run(B,method)
    dest.with_suffix('.progress').replace(dest)
    g.log('DONE',tag)
if __name__=='__main__':bench(*sys.argv[1].split('=',1))
