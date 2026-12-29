"""Packed time-key / rotated-value baseline. Fuse 64-token unpacking, attention and partial reduction."""
import triton
import triton.language as tl
import latency24 as L
from latency24 import torch,F,k,g,np,sys,gc
@triton.jit
def _partial(Q,KC,KM,VC,VM,LUT,R,CT,KT,VT,O,LSE,CO,SI,VALID,N:tl.constexpr,G:tl.constexpr,CENTER:tl.constexpr,PRE:tl.constexpr):
    b=tl.program_id(0)
    p=tl.program_id(1)
    d=tl.arange(0,128)
    i=tl.arange(0,64)
    j=tl.arange(0,16)
    qr=tl.load(Q+(b*G+j[:,None])*128+d[None,:],mask=j[:,None]<G,other=0.)
    if p==N:
        where=(b*64+i[:,None])*128+d[None,:]
        x=tl.load(KT+where)
        y=tl.load(VT+where)
    else:
        base=(b*128+d[None,:])*N+p
        code=(tl.load(KC+base*16+i[:,None]//4).to(tl.int32)>>(2*(i[:,None]%4)))&3
        off=base*4+(i[:,None]//32)*2
        a=tl.load(LUT+tl.load(KM+off).to(tl.int32))
        h=tl.load(LUT+tl.load(KM+off+1).to(tl.int32))
        val=a+code*((h-a)*(1./3.))
        if CENTER:
            val+=tl.load(CT+b*128+d)[None,:]
        x=val.to(tl.bfloat16)
        if PRE:
            # Rotate the two BF16 halves after adding the bias.
            r1,r2=tl.split(tl.permute(tl.reshape(x,(64,2,64)),(0,2,1)))
            half=tl.arange(0,64)
            loc=(p*64+i[:,None])*128+half[None,:]
            cos=tl.load(CO+loc)
            sin=tl.load(SI+loc)
            z1=((r1*cos).to(tl.bfloat16)-(r2*sin).to(tl.bfloat16)).to(tl.bfloat16)
            z2=((r2*cos).to(tl.bfloat16)+(r1*sin).to(tl.bfloat16)).to(tl.bfloat16)
            x=tl.reshape(tl.permute(tl.join(z1,z2),(0,2,1)),(64,128))
        idx=((b*N+p)*64+i[:,None])*128+d[None,:]
        vbits=(tl.load(VC+idx//4).to(tl.int32)>>(2*(d[None,:]%4)))&3
        vo=(idx//32)*2
        va=tl.load(LUT+tl.load(VM+vo).to(tl.int32))
        vz=tl.load(LUT+tl.load(VM+vo+1).to(tl.int32))
        vv=va+vbits*((vz-va)*(1./3.))
        y=vv.to(tl.bfloat16)
    scores=tl.dot(qr,tl.trans(x))*0.12751743082459868
    if p==N:
        scores=tl.where(i[None,:]<VALID,scores,-float("inf"))
    m=tl.max(scores,axis=1)
    probs=tl.exp2(scores-m[:,None])
    denom=tl.sum(probs,axis=1)
    z=tl.dot(probs.to(tl.bfloat16),y)/denom[:,None]
    index=(b*G+j)*(N+1)+p
    tl.store(O+index[:,None]*128+d[None,:],z,mask=j[:,None]<G)
    tl.store(LSE+index,m+tl.log2(denom),mask=j<G)
@triton.jit
def _reduce(O,LSE,Out,Tail,T:tl.constexpr):
    a=tl.program_id(0)
    t=tl.arange(0,T)
    d=tl.arange(0,128)
    h=tl.load(LSE+a*T+t)
    prob=tl.exp2(h-tl.max(h,axis=0))
    vals=tl.load(O+(a*T+t[:,None])*128+d[None,:])
    denom=tl.sum(prob,axis=0)
    pre=tl.where(t==T-1,0.,prob)
    tail=tl.where(t==T-1,prob,0.)
    tl.store(Out+a*128+d,tl.sum(pre[:,None]*vals,axis=0)/denom)
    tl.store(Tail+a*128+d,tl.sum(tail[:,None]*vals,axis=0)/denom)

from origin25 import Checkpoint,components,save,prekeys,rotate,quant
from torch.nn.attention import sdpa_kernel,SDPBackend
import time,hashlib
@torch.inference_mode()
def main(tag,path,B,T):
    m=Checkpoint(path)
    g.settings()
    H=k.matrix(m)
    layers=[m.layer(i) for i in range(m.cfg.num_hidden_layers)]
    E=m.param(m.root+'embed_tokens.weight').bfloat16().cuda()
    head=m.head();norm=k.weights(m)
    means=torch.load(g.D/(tag+'_const25.pt'),map_location='cpu',weights_only=True)[:,0].cuda()
    lut=torch.arange(256,device='cuda').byte().view(torch.float8_e4m3fn).float()
    h,G=m.h,m.g
    N=T//64-1;n=N*64
    ids=m.ids('test',T,B,0).cuda()
    pos,cs=m.position(torch.zeros((1,T,1),device="cuda",dtype=torch.bfloat16))
    Hs=E[ids[:,:n]]
    pk=[('t',torch.arange(h,device='cuda'),9)]
    pv=[('r',torch.arange(h,device='cuda'),9)]
    native=[];cache={'tr':[],'hom':[],'preB':[]}
    scratch=[]
    cs=tuple(v.contiguous() for v in cs)
    assert cs[1].abs().mean()>.1 and cs[0].shape[-1]==128 and cs[0].dtype==torch.bfloat16
    assert all(torch.equal(v[:,:,:64],v[:,:,64:]) for v in cs)
    def pack(x,v,mu,shift):
        K=L.encode(x.float()-mu[:,:,None,:] if shift else x,pk,H)
        V=L.encode(v,pv,H)
        (kc,km),(vc,vm)=K[0],V[0]
        assert sum(t.nbytes for t in (kc,km,vc,vm))==5*x.numel()//8
        return kc,km.view(torch.uint8),vc,vm.view(torch.uint8),mu
    # Same uncompressed prefill to isolate the cost of the following decode block.
    for i,l in enumerate(layers):
        att=l.self_attn
        sub=tuple(u[:,:n] for u in cs)
        _,K,V,_=components(att,l.input_layernorm(Hs),sub)
        x=F.pad(K.bfloat16(),(0,0,0,64)).contiguous()
        v=F.pad(V.bfloat16(),(0,0,0,64)).contiguous()
        native.append((x,v))
        mu=means[i].repeat(B,1,1).contiguous()
        for name in ('tr','hom'):cache[name].append(pack(x[:,:,:n],v[:,:,:n],mu,name=='hom'))
        bias=att.k_proj.bias.view(1,h,128).expand(B,-1,-1).float().contiguous()
        pre=prekeys(att,l.input_layernorm(Hs))
        cache['preB'].append(pack(pre,v[:,:,:n],bias,True))
        scratch.append(torch.empty_like(x[:,:,:64]).contiguous())
        if i==0:
            kc,km,vc,vm,_=cache['preB'][-1]
            c=torch.stack([(kc>>(2*r))&3 for r in range(4)],-1).flatten(-2).unflatten(-1,(2,32)).float()
            a,b=km.view(torch.float8_e4m3fn).float().unbind(-1)
            de=g.restore((a.unsqueeze(-1)+c*((b-a)/3).unsqueeze(-1)).flatten(-2),True)+bias[:,:,None]
            assert torch.equal(de.bfloat16(),(quant(pre-bias[:,:,None],'end')+bias[:,:,None]).bfloat16())
            restored=rotate(de.bfloat16(),sub)
            del c,a,b,de
        del pre
        Hs=l(Hs,position_ids=pos[:,:n],position_embeddings=sub)
        del K,V
    g.log('ready',B,T,torch.cuda.max_memory_allocated()//1048576)
    tmp=torch.empty((B*h*G,N+1,128),device='cuda')
    lse=torch.empty((B*h*G,N+1),device='cuda')
    out=torch.empty((B,h*G,1,128),device='cuda')
    tail=torch.empty_like(out)
    for i,l in enumerate(layers):
        def fn(hidden_states,position_embeddings,ii=i,**kw):
            att=layers[ii].self_attn
            if method=='preB':
                hid=hidden_states
                q=rotate(att.q_proj(hid).reshape(B,1,-1,128).transpose(1,2),position_embeddings)
                un=att.k_proj(hid).reshape(B,1,h,128).transpose(1,2)
                scratch[ii][:,:,j:j+1].copy_(un)
                key=rotate(un,position_embeddings)
                val=att.v_proj(hid).reshape(B,1,h,128).transpose(1,2)
            else:q,key,val,_=components(att,hidden_states,position_embeddings)
            q=q.reshape(B,-1,1,128).bfloat16().contiguous()
            x,v=native[ii]
            x[:,:,n+j:n+j+1].copy_(key);v[:,:,n+j:n+j+1].copy_(val)
            if method=='ref':
                y=F.scaled_dot_product_attention(q,x[:,:,:n+j+1],v[:,:,:n+j+1],enable_gqa=True)
            else:
                kc,km,vc,vm,mu=cache[method][ii]
                xt=x[:,:,n:].contiguous();vt=v[:,:,n:].contiguous()
                _partial[(B*h,N+1)](q,kc,km,vc,vm,lut,H,mu,xt,vt,tmp,lse,cs[0],cs[1],j+1,N,G,method!='tr',method=='preB',num_warps=4,num_stages=1,enable_fp_fusion=False)
                _reduce[(B*h*G,)](tmp,lse,out,tail,N+1)
                y=(out.flatten(0,2)@H.T+tail.flatten(0,2)).view_as(q).bfloat16()
                if j==63:pack(scratch[ii] if method=='preB' else xt,vt,mu,method!='tr')
                if method=='preB' and ii==0 and cycle<0 and j==0:
                    vref=next(g.apply(v[:,:,:n].float(),'r',H,[9])).bfloat16()
                    check=F.scaled_dot_product_attention(q,torch.cat([restored,xt[:,:,:1]],2),torch.cat([vref,vt[:,:,:1]],2),enable_gqa=True)
                    rel=float((y.float()-check.float()).norm()/check.float().norm())
                    g.log('readcheck',B,rel)
                    assert rel<.03
            return att.o_proj(y.transpose(1,2).flatten(2)),None
        l.self_attn.forward=fn
    rng=np.random.default_rng(25)
    rows=[]
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for cycle in range(-1,5):
            for method in rng.permutation(['ref','tr','hom','preB']).tolist():
                tok=ids[:,n:n+1]
                torch.cuda.synchronize()
                start=time.perf_counter()
                for j in range(64):
                    cur=E[tok]
                    for l in layers:
                        cur=l(cur,position_ids=pos[:,n+j:n+j+1],position_embeddings=tuple(u[:,n+j:n+j+1] for u in cs))
                    logits=k.final_logits(cur[:,0],m,norm,head)
                    tok=logits.argmax(-1,keepdim=True)
                torch.cuda.synchronize()
                sec=time.perf_counter()-start
                assert torch.isfinite(logits).all()
                g.log(B,T,method,cycle,round(B*64/sec,2))
                if cycle>=0:rows.append(dict(batch=B,end=T,method=method,repeat=cycle,elapsed=sec,throughput=B*64/sec,last=hashlib.sha256(str(tok.tolist()).encode()).hexdigest()))
    save(g.D/f'{tag}_packed28_{B}_{T}.csv',rows)
    g.log('DONE',B,T)
if __name__=='__main__':
    for b in [1,4]:
        main(*sys.argv[1].split('=',1),b,8192)
        gc.collect();torch.cuda.empty_cache()
