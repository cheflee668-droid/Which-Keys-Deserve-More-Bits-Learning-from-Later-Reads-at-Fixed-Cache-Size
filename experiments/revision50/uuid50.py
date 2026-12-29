"""Greedy UUID retrieval with a common prompt and a separate cache per method."""
from cal50 import *
from public39.eval_synthetic_constants import string_match_all
import rdata39,hashlib,sys
@torch.inference_mode()
def run(tag,path,size=8192,n=128):
    assert tag=='mini'
    g.settings()
    m=Checkpoint(path)
    H=k.matrix(m);plans=getplans(tag)
    methods=['BF','Fixed','MSE','Flat','Paired']
    B=len(methods)
    data=rdata39.make(path,'revision_'+tag,size,'niah_multikey_3',n)
    E=m.param(m.root+'embed_tokens.weight').bfloat16().cuda()
    head=m.head() if 'lm_head.weight' in m.idx else E
    norm=k.weights(m)
    layers=[m.layer(i) for i in range(m.cfg.num_hidden_layers)]
    cspos,cs=m.position(E.new_zeros(1,size,1))
    eos={m.tok.token_to_id(t) for t in ['<|im_end|>','<|endoftext|>']}
    mem=E.new_empty(len(layers),2,B,m.h,size,128)
    tail=E.new_empty(len(layers),B,m.h,64,128)
    for i,l in enumerate(layers):
        def readout(hidden_states,position_embeddings,ii=i,**kw):
            att=layers[ii].self_attn
            q,K,V,_=components(att,hidden_states,position_embeddings)
            key,val=mem[ii].unbind(0)
            P=prekeys(att,hidden_states)
            shift=A.shift0(P,att)
            def seal(start,end,X,Y):
                pre=tuple(t[:,start:end] for t in cs)
                pv=packed_value(Y,H)
                for j,method in enumerate(methods[1:],1):
                    bits=plans[method][ii]
                    p=X[:1] if start==0 else X[j:j+1]
                    if start==0:rec=A.reconstruct(p,shift,bits)
                    else:
                        w=(p-shift).transpose(-1,-2).unflatten(-1,(-1,32))
                        rec=A.cells(w,bits[None,:,:,None,None])[-1].flatten(-2).transpose(-1,-2)+shift
                    key[j:j+1,:,start:end]=rotate(rec.bfloat16(),pre)
                val[1:,:,start:end]=pv if start==0 else pv[1:]
            if left==0:
                key[:,:,:right]=K
                val[:,:,:right]=V
                end=right//64*64
                seal(0,end,P[:,:,:end],V[:,:,:end])
                tail[ii,:,:,:right-end]=P[:,:,end:]
                a=F.scaled_dot_product_attention(q.flatten(1,2).bfloat16(),K.bfloat16(),V.bfloat16(),is_causal=True,enable_gqa=True)
            else:
                key[:,:,left:right]=K;val[:,:,left:right]=V
                tail[ii,:,:,left%64]=P[:,:,0]
                a=F.scaled_dot_product_attention(q.flatten(1,2).bfloat16(),key[:,:,:right],val[:,:,:right],enable_gqa=True)
                if right%64==0:seal(right-64,right,tail[ii].float(),val[:,:,right-64:right].float())
            return att.o_proj(a.transpose(1,2).flatten(2)),None
        l.self_attn.forward=readout
    dest=target/f'{tag}_uuid{size}_50.csv'
    tmp=dest.with_suffix('.progress')
    rows=read(tmp) if tmp.exists() else []
    for j,(prompt,answers,budget) in enumerate(data):
        if j<len(rows)//B:continue
        ids=m.tok.encode(prompt,add_special_tokens=False).ids
        assert len(ids)+budget<=size and len(ids)>.60*size
        left=0;right=len(ids)-1
        x=E[torch.tensor([ids[:-1]],device='cuda')]
        for l in layers:x=l(x,position_ids=cspos[:,:right],position_embeddings=tuple(t[:,:right] for t in cs))
        token=torch.full((B,1),ids[-1],device='cuda')
        done=[False]*B;made=[[] for _ in methods]
        for step in range(budget):
            left=right;right=left+1
            x=E[token]
            for l in layers:x=l(x,position_ids=cspos[:,left:right],position_embeddings=tuple(t[:,left:right] for t in cs))
            token=k.final_logits(x[:,0],m,norm,head).argmax(-1,keepdim=True)
            for b,y in enumerate(token.flatten().tolist()):
                if y in eos:done[b]=True
                if not done[b]:made[b].append(y)
            if all(done):break
        for method,out_tokens in zip(methods,made):
            text=m.tok.decode(out_tokens)
            score=string_match_all([text],[answers])/100
            rows.append(dict(item=j,mode=method,sha=hashlib.sha256(prompt.encode()).hexdigest(),length=len(ids),tokens=len(out_tokens),score=score,pred=hashlib.sha256(text.encode()).hexdigest()))
        save(tmp,rows)
        if j%4==0:g.log(tag,size,j,torch.cuda.max_memory_allocated()/2**20)
    assert len(rows)==B*n
    tmp.replace(dest)
    g.log('DONE',tag,size)
if __name__=='__main__':run(*sys.argv[1].split('=',1),*map(int,sys.argv[2:]))
