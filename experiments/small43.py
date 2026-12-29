"""Packed time-key / rotated-value baseline. Fuse 64-token unpacking, attention and partial reduction."""
import triton
import pack38 as pk,plan38 as A
import triton.language as tl
import latency24 as L
from latency24 import torch,F,k,g,np,sys,gc
@triton.jit
def _direct(Q,KC,KS,KL,VC,VS,VL,KT,VT,O,LSE,VALID,N:tl.constexpr,G:tl.constexpr,HQQ:tl.constexpr):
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
        u=(b*128+d[None,:])*N+p
        codes=tl.load(KC+u*4+i[:,None]//16)
        kl=(codes>>(2*(i[:,None]%16)))&3
        if HQQ:x=((kl-tl.load(KL+u).to(tl.float32))*tl.load(KS+u).to(tl.float32)).to(tl.bfloat16)
        else:x=(tl.load(KL+u).to(tl.float32)+kl*tl.load(KS+u).to(tl.float32)).to(tl.bfloat16)
        v=(b*N+p)*64+i[:,None]
        vc=tl.load(VC+v*8+d[None,:]//16)
        vl=(vc>>(2*(d[None,:]%16)))&3
        u2=v*2+d[None,:]//64
        if HQQ:y=((vl-tl.load(VL+u2).to(tl.float32))*tl.load(VS+u2).to(tl.float32)).to(tl.bfloat16)
        else:y=(tl.load(VL+u2).to(tl.float32)+vl*tl.load(VS+u2).to(tl.float32)).to(tl.bfloat16)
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
def _partial(Q,KC,KM,VC,VM,LUT,R,CT,KT,VT,O,LSE,CO,SI,VALID,N:tl.constexpr,G:tl.constexpr,CENTER:tl.constexpr,PRE:tl.constexpr,EXT:tl.constexpr,MIX:tl.constexpr,PAIR:tl.constexpr):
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
        base=((b*N+p)*128+d[None,:])*20
        code=(tl.load(KC+base+4+i[:,None]//4).to(tl.int32)>>(2*(i[:,None]%4)))&3
        head=tl.load(KC+base).to(tl.int32)
        one=tl.load(LUT+head)
        two=tl.load(LUT+tl.load(KC+base+1).to(tl.int32))
        u=tl.load(KC+base+2).to(tl.int32)
        v=tl.load(KC+base+3).to(tl.int32)
        word=u|(v<<8)
        if p==0:
            lo=tl.broadcast_to(one,(64,128))
            hi=tl.broadcast_to(two,(64,128))
            loc=tl.broadcast_to(i[:,None]==0,(64,128))
            special=tl.broadcast_to(word,(64,128)).to(tl.uint16).to(tl.bfloat16,bitcast=True)
        else:
            start=i[:,None]<32
            if EXT:
                flag=(head==127)|(one>two)
                lo=tl.where(flag,two,tl.where(start,one,tl.load(LUT+u)))
                hi=tl.where(flag,tl.where(head==127,two,one),tl.where(start,two,tl.load(LUT+v)))
                loc=flag&(i[:,None]==(word&63))
                special=(((word>>6)<<6)|(code<<4)).to(tl.uint16).to(tl.bfloat16,bitcast=True)
            else:
                lo=tl.where(start,one,tl.load(LUT+u))
                hi=tl.where(start,two,tl.load(LUT+v))
                loc=tl.broadcast_to(i[:,None]<0,(64,128))
                special=tl.broadcast_to(one,(64,128)).to(tl.bfloat16)
        if PAIR:
            mapp=tl.load(KM+b*128+d).to(tl.int32)
            donor=mapp&127
            otherbase=((b*N+p)*128+donor[None,:])*20
            top=(tl.load(KC+otherbase+4+i[:,None]//4).to(tl.int32)>>(2*(i[:,None]%4)))&2
            width=tl.where(mapp>=128,7.,tl.where(mapp==d,3.,1.))
            code=tl.where(mapp[None,:]>=128,code|(top<<1),tl.where(mapp[None,:]==d[None,:],code,code&1))
            val=lo+code*tl.div_rn(hi-lo,tl.broadcast_to(width[None,:],(64,128)))+tl.load(CT+b*128+d)[None,:]
        else:
            val=lo+code*((hi-lo)*(1./3.))+tl.load(CT+b*128+d)[None,:]
        x=tl.where(loc,special,val.to(tl.bfloat16))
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
        if MIX:
            loc0=(b*N+p)*2048
            tag=(tl.load(VC+loc0+i//4).to(tl.int32)>>(2*(i%4)))&3
            bits=1<<tag
            base0=(tl.cumsum(bits,axis=0)-bits+1)[:,None]
            vp=VC+loc0+base0*16+d[None,:]//8
            vbits=tl.full((64,128),0,tl.int32)
            for plane in tl.static_range(4):
                frag=tl.load(vp+plane*16,mask=bits[:,None]>plane,other=0).to(tl.int32)
                vbits+=((frag>>(d[None,:]%8))&1)<<plane
            gap=1./((1<<bits[:,None])-1)
        else:
            vbits=(tl.load(VC+idx//4).to(tl.int32)>>(2*(d[None,:]%4)))&3
            gap=1./3.
        vo=(idx//32)*2
        va=tl.load(LUT+tl.load(VM+vo).to(tl.int32))
        vz=tl.load(LUT+tl.load(VM+vo+1).to(tl.int32))
        vv=va+vbits*((vz-va)*gap)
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
from vpack32 import encode,decode,vpack,vread,decision,anchor,reassemble
import os
import kivi39,hpack39,hqq39
def official(x,v):
    key=kivi39.pack(x.transpose(-2,-1).contiguous().half(),64,2)
    val=kivi39.pack(v.contiguous().half(),64,2)
    assert sum(a.nbytes for a in (*key,*val))==x.numel()*5//8
    return (*key,*val)
@torch.inference_mode()
def main(tag,path,B,T):
    g.settings()
    m=Checkpoint(path);H=k.matrix(m)
    assert m.cfg.model_type=='qwen2'
    layers=[m.layer(i) for i in range(m.cfg.num_hidden_layers)]
    E=m.param(m.root+'embed_tokens.weight').bfloat16().cuda()
    head=m.head() if 'lm_head.weight' in m.idx else E;norm=k.weights(m)
    lut=torch.arange(256,device='cuda').byte().view(torch.float8_e4m3fn).float()
    h,G=m.h,m.g
    N=T//64-1;n=N*64
    ids=m.ids('test',T,B,0).cuda()
    pos,cs=m.position(torch.zeros((1,T,1),device='cuda',dtype=torch.bfloat16));assert cs[0].dtype==torch.bfloat16 and float(cs[1].float().abs().mean())>.1
    cs=tuple(v.contiguous() for v in cs)
    Hs=E[ids[:,:n]]
    native=[];scratch=[]
    pv=[('r',torch.arange(h,device='cuda'),9)]
    modes=['sinkK','Mass','KIVI','HQQ']
    plans=A.loadplan(tag)['Mass']
    links=[pk.pairmap(x).repeat(B,1) for x in plans]
    equals=[pk.pairmap(torch.full_like(x,2)).repeat(B,1) for x in plans]
    cache={t:[] for t in modes}
    checks=[]
    def pack(P,Q,V,b,context,name,first,ix):
        rule='Odds' if name in ('Joint','vRank') else name
        if name in ('Mass','sinkK'):
            table=links[ix] if name=='Mass' else equals[ix]
            if first:kc=pk.slow(P,b,table[:h],True)
            else:kc=pk.fast(P,b,table,lut,name=='Mass')
        else:kc=encode(P,b,Q,context,rule,first)
        if name in ('Joint','vRank'):
            vc,vm,target=vpack(P,Q,context,V,H,name)
        else:
            vc,vm=L.encode(V,pv,H)[0];vm=vm.view(torch.uint8)
        assert kc.numel()+vc.numel()+vm.numel()==P.numel()*5//8
        return kc,vc,vm
    for i,l in enumerate(layers):
        att=l.self_attn
        sub=tuple(u[:,:n] for u in cs)
        normalized=l.input_layernorm(Hs)
        Q,K,V,_=components(att,normalized,sub)
        x=F.pad(K.bfloat16(),(0,0,0,64)).contiguous()
        v=F.pad(V.bfloat16(),(0,0,0,64)).contiguous()
        native.append((x,v))
        bias=att.k_proj.bias.view(1,h,1,128).expand(B,-1,-1,-1).float().contiguous()
        pre=prekeys(att,normalized)
        scratch.append((torch.empty_like(x[:,:,:64]).contiguous(),torch.empty(B,h,G,64,128,device='cuda',dtype=torch.bfloat16)))
        for method in modes:
            if method in ('KIVI','HQQ'):
                cache[method].append((official if method=='KIVI' else hpack39.both)(K,V))
                continue
            kc,vc,vm=pack(pre,Q,V,bias,cs,method,True,i)
            cache[method].append((kc,vc,vm,bias))
            if i in [0,13] and method in ['Joint','Odds','MSE','vRank']:
                rec=decode(kc,bias,True)
                use,f,a,_=decision(pre,bias,Q,cs,'MSE' if method=='MSE' else 'Odds')
                target=reassemble(torch.where(use,a,f))
                target[:,:,:64]=anchor(pre,bias)
                assert torch.equal(rec,target)
                if method in ('Joint','vRank'):
                    pred=vread(vc,vm); truth=vpack(pre,Q,cs,V,H,method)[2]; g.log("packError",method,float((pred-truth).abs().max()),int((pred!=truth).sum())); assert torch.allclose(pred,truth,atol=1.e-6,rtol=1.e-6)
        Hs=l(Hs,position_ids=pos[:,:n],position_embeddings=sub)
        del pre,normalized,Q,K,V
    g.log('ready',B,T,torch.cuda.max_memory_allocated()//1048576)
    tmp=torch.empty((B*h*G,N+1,128),device='cuda')
    lse=torch.empty((B*h*G,N+1),device='cuda')
    out=torch.empty((B,h*G,1,128),device='cuda')
    tail=torch.empty_like(out)
    for i,l in enumerate(layers):
        def fn(hidden_states,position_embeddings,ii=i,**kw):
            att=layers[ii].self_attn
            q=rotate(att.q_proj(hidden_states).reshape(B,1,-1,128).transpose(1,2),position_embeddings)
            un=att.k_proj(hidden_states).reshape(B,1,h,128).transpose(1,2)
            key=rotate(un,position_embeddings)
            val=att.v_proj(hidden_states).reshape(B,1,h,128).transpose(1,2)
            q=q.reshape(B,-1,1,128).bfloat16().contiguous()
            x,v=native[ii]
            x[:,:,n+j:n+j+1].copy_(key);v[:,:,n+j:n+j+1].copy_(val)
            if method=='ref':
                y=F.scaled_dot_product_attention(q,x[:,:,:n+j+1],v[:,:,:n+j+1],enable_gqa=True)
            elif method in ('KIVI','HQQ'):
                xt=x[:,:,n:].contiguous();vt=v[:,:,n:].contiguous()
                _direct[(B*h,N+1)](q,*cache[method][ii],xt,vt,tmp,lse,j+1,N,G,method=='HQQ',num_warps=4,num_stages=1,enable_fp_fusion=False)
                _reduce[(B*h*G,)](tmp,lse,out,tail,N+1)
                y=(out+tail).bfloat16()
                if j==63:(official if method=='KIVI' else hpack39.both)(xt,vt)
                if ii in (0,13) and cycle<0 and j==0:
                    quantizer=kivi39 if method=='KIVI' else hqq39
                    restored=quantizer.encode(x[:,:,:n],True).bfloat16()
                    vref=quantizer.encode(v[:,:,:n],False).bfloat16()
                    check=F.scaled_dot_product_attention(q,torch.cat([restored,xt[:,:,:1]],2),torch.cat([vref,vt[:,:,:1]],2),enable_gqa=True)
                    rel=float((y.float()-check.float()).norm()/check.float().norm())
                    g.log('readcheck',method,ii,rel)
                    assert rel<.04,rel
                    checks.append((method,rel))
            else:
                buf,prev=scratch[ii]
                buf[:,:,j:j+1].copy_(un)
                if method=='Joint':prev[:,:,:,j:j+1].copy_(q.view(B,h,G,1,128))
                kc,vc,vm,mu=cache[method][ii]
                xt=x[:,:,n:].contiguous();vt=v[:,:,n:].contiguous()
                mix=method in ('Joint','vRank')
                _partial[(B*h,N+1)](q,kc,links[ii],vc,vm,lut,H,mu,xt,vt,tmp,lse,cs[0],cs[1],j+1,N,G,True,True,mix,mix,method=='Mass',num_warps=4,num_stages=1,enable_fp_fusion=False)
                _reduce[(B*h*G,)](tmp,lse,out,tail,N+1)
                y=(out.flatten(0,2)@H.T+tail.flatten(0,2)).view_as(q).bfloat16()
                if j==63:
                    # All tail positions are translated by the same block offset.
                    small=tuple(torch.cat((z[:,n:],z[:,64:65]),1) for z in cs)
                    pack(buf.float(),prev.float() if mix else None,vt.float(),mu,small,method,False,ii)
                if ii in (0,13) and cycle<0 and j==0:
                    restored=rotate(pk.unpack38(kc,mu,links[ii][:h]) if method=='Mass' else decode(kc,mu,True),sub)
                    vref=(vread(vc,vm)@H.T).bfloat16() if mix else next(g.apply(v[:,:,:n].float(),'r',H,[9])).bfloat16()
                    check=F.scaled_dot_product_attention(q,torch.cat([restored,xt[:,:,:1]],2),torch.cat([vref,vt[:,:,:1]],2),enable_gqa=True)
                    rel=float((y.float()-check.float()).norm()/check.float().norm())
                    g.log('readcheck',method,ii,rel)
                    assert rel<.04,rel
                    checks.append((method,rel))
            return att.o_proj(y.transpose(1,2).flatten(2)),None
        l.self_attn.forward=fn
    rng=np.random.default_rng(3278)
    rows=[]
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for cycle in range(-1,int(os.getenv('ROUNDS','5'))):
            for method in rng.permutation(['ref']+modes).tolist():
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
                if cycle>=0:
                    rows.append(dict(batch=B,end=T,method=method,repeat=cycle,elapsed=sec,throughput=B*64/sec,check=(0.0 if method=='ref' else max(value for key,value in checks if key==method)),last=hashlib.sha256(str(tok.tolist()).encode()).hexdigest()))
                    save(g.D/'measure43'/f'{tag}_{B}small43.progress',rows)
    save(g.D/'measure43'/f'{tag}_allcodec{B}.csv',rows)
    g.log('DONE',B,T)
if __name__=='__main__':
    for B in [1,4]:main(*sys.argv[1].split('=',1),B,8192)
