"""Greedy RULER. BF16 prefill shared until the final prompt token, no lookahead at generation."""
from score40 import *
from bench39 import _reduce
import triton,triton.language as tl
import rdata42,hashlib,json
from public39.eval_synthetic_constants import string_match_all
@triton.jit
def _read(Q,K,V,Tail,At,Start,Out,LSE):
    a=tl.program_id(0)
    p=tl.program_id(1)
    i=p*64+tl.arange(0,64)
    d=tl.arange(0,128)
    j=tl.arange(0,16)
    cut=tl.load(Start)
    pos=tl.load(At)
    q=tl.load(Q+(a*4+j[:,None])*128+d[None,:],mask=j[:,None]<4,other=0.)
    key=tl.load(K+(a*8192+i[:,None])*128+d[None,:])
    vh=tl.where(a<8,a,8+a%8)
    z=tl.load(V+(vh*8192+i[:,None])*128+d[None,:])
    extra=tl.load(Tail+(a*128+(i[:,None]%128))*128+d[None,:])
    val=tl.where(i[:,None]<cut,z,extra)
    s=tl.dot(q,tl.trans(key))*0.12751743082459868
    s=tl.where(i[None,:]<=pos,s,-float("inf"))
    top=tl.where(p*64<=pos,tl.max(s,axis=1),0.)
    ex=tl.exp2(s-top[:,None])
    denom=tl.maximum(1.,tl.sum(ex,1))
    y=tl.dot(ex.to(tl.bfloat16),val)/denom[:,None]
    ix=(a*4+j)*128+p
    tl.store(Out+ix[:,None]*128+d[None,:],y,mask=j[:,None]<4)
    tl.store(LSE+ix,tl.where(p*64<=pos,top+tl.log2(denom),-float("inf")),mask=j<4)
@torch.inference_mode()
def run(tag,path):
    g.settings();m=Checkpoint(path)
    assert m.h==8 and m.g==4
    embed=m.param(m.root+'embed_tokens.weight').bfloat16().cuda()
    head=m.head();norm=k.weights(m);H=k.matrix(m)
    layers=[m.layer(i) for i in range(32)]
    maps=A.loadplan(tag);maps.update(load40(tag))
    maps['First']=torch.full_like(maps['Mass'],2)
    modes=['BF','First','Flat','Mass','Raw']
    B=len(modes);h=m.h
    Z=lambda *shape:torch.zeros(shape,device='cuda',dtype=torch.bfloat16)
    keys=Z(32,B,8,8192,128);vals=Z(32,2,8,8192,128);live=Z(32,B,8,128,128)
    pos,cs=m.position(Z(1,8192,1))
    at=torch.zeros(1,dtype=torch.long,device='cuda')
    begin=at.clone();tok=at.expand(B,1).clone()
    tmp=torch.empty(B*32,128,128,device='cuda');lse=torch.empty(B*32,128,device='cuda')
    y0=torch.empty(B,32,1,128,device='cuda');y1=torch.empty_like(y0)
    def lookup(q,i):
        _read[(B*8,128)](q,keys[i],vals[i],live[i],at,begin,tmp,lse,num_warps=4,num_stages=1)
        _reduce[(B*32,)](tmp,lse,y0,y1,128)
        return (y0+y1).bfloat16()
    native=[l.self_attn.forward for l in layers]
    fns=[]
    for i,l in enumerate(layers):
        def fn(hidden_states,position_embeddings,ii=i,**kw):
            att=layers[ii].self_attn
            q=rotate(att.q_proj(hidden_states).view(B,1,32,128).transpose(1,2),position_embeddings).contiguous()
            key=rotate(att.k_proj(hidden_states).view(B,1,h,128).transpose(1,2),position_embeddings)
            val=att.v_proj(hidden_states).view(B,1,h,128).transpose(1,2)
            keys[ii].index_copy_(2,at,key);live[ii].index_copy_(2,at%128,val)
            y=lookup(q,ii)
            return att.o_proj(y.transpose(1,2).flatten(2)),None
        fns.append(fn);l.self_attn.forward=fn
    def decode():
        x=embed[tok]
        sub=tuple(t.index_select(1,at) for t in cs)
        for l in layers:x=l(x,position_ids=at.view(1,1),position_embeddings=sub)
        return k.final_logits(x[:,0],m,norm,head).argmax(-1)
    def prefill(ids):
        n=len(ids)-1;cut=n//64*64
        X=embed[torch.tensor([ids[:-1]],device='cuda')]
        sub=tuple(t[:,:n] for t in cs)
        for i,l in enumerate(layers):
            att=l.self_attn
            U=l.input_layernorm(X)
            P=prekeys(att,U);shift=A.shift0(P,att)
            K=rotate(P.bfloat16(),sub)
            V=att.v_proj(U).view(1,n,h,128).transpose(1,2)
            keys[i,0,:,:n]=K[0]
            vals[i,0,:,:n]=V[0]
            vals[i,1,:,:cut]=value(V[:,:,:cut].float(),'F',H).bfloat16()[0]
            vals[i,1,:,cut:n]=V[0,:,cut:n]
            keys[i,1:,:,cut:n]=K[0,:,cut:n]
            for b,name in enumerate(modes[1:],1):
                pk=A.reconstruct(P[:,:,:cut],shift,maps[name][i])
                keys[i,b,:,:cut]=rotate(pk,tuple(t[:,:cut] for t in cs))[0]
            del P,pk,K,V
            # Native causal transformer, chunk the independent feed-forward positions.
            att.forward=native[i]
            Y=att(hidden_states=U,position_embeddings=sub,attention_mask=None,position_ids=pos[:,:n])[0]
            X+=Y
            for part in X.split(512,1):part.add_(l.mlp(l.post_attention_layernorm(part)))
            del U,Y
            att.forward=fns[i]
        begin.fill_(n)
        return n
    def check(i,n):
        at.fill_(n-1)
        q=torch.randn((B,32,1,128),device='cuda',dtype=torch.bfloat16)
        expected=[]
        for b in range(B):
            expected.append(F.scaled_dot_product_attention(q[b:b+1],keys[i,b:b+1,:,:n],vals[i,min(1,b):min(1,b)+1,:,:n],enable_gqa=True))
        ref=torch.cat(expected).float()
        err=float((lookup(q,i).float()-ref).norm()/ref.norm())
        assert err<.035,err
        return err
    s=torch.cuda.Stream();s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):decode()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=s):output=decode()
        dest=g.D/'measure42'/(tag+'_ruler42.csv');tmpfile=dest.with_suffix('.progress')
        items=read(tmpfile) if tmpfile.exists() else []
        g.log('ready',tag,torch.cuda.max_memory_allocated()//1048576)
        for task in ['vt','niah_multikey_3']:
            data=rdata42.make(path,'new42_'+tag,8192,task,32)
            for j,(prompt,answers,budget) in enumerate(data):
                if any(r['task']==task and int(r['item'])==j for r in items):continue
                ids=m.tok.encode(prompt,add_special_tokens=False).ids
                assert len(ids)+budget<=8192 and len(ids)>6000,(len(ids),budget)
                n=prefill(ids);e=check(12,n) if j==0 else 0.
                tok.fill_(ids[-1]);end=torch.zeros(B,dtype=torch.bool,device='cuda');seq=[]
                for t in range(budget):
                    at.fill_(n+t);graph.replay()
                    tok[:,0].copy_(output);seq.append(output.clone())
                    end|=output==m.cfg.eos_token_id
                    if t%16==15 and bool(end.all()):break
                for mode,preds in zip(modes,torch.stack(seq,1).tolist()):
                    done=m.cfg.eos_token_id in preds
                    if done:preds=preds[:preds.index(m.cfg.eos_token_id)]
                    response=m.tok.decode(preds)
                    score=string_match_all([response],[answers])/100
                    items.append(dict(model=tag,task=task,item=j,method=mode,prompt=len(ids),tokens=len(preds),ended=int(done),cap=budget,score=score,sha=hashlib.sha256(prompt.encode()).hexdigest(),answers=json.dumps(answers),generated=json.dumps(response),check=e))
                save(tmpfile,items)
                g.log(task,j,[t['score'] for t in items[-B:]],torch.cuda.max_memory_allocated()//1048576)
        assert len(items)==320
        tmpfile.replace(dest);g.log('DONE',tag)
if __name__=='__main__':run(*sys.argv[1].split('=',1))
