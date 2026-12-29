"""Greedy answer audit. Right-ragged prompt forcing, fixed physical positions, no attention to padding."""
from score40 import *
import numpy as np
from matched41 import packed_value
import plan38 as A, re, hashlib
from scale_study import corpus
def numeric(s):
    t=re.findall(r'[-+]?(?:\d+(?:\.\d+)?|\.\d+)',s.replace(',',''))
    return format(float(t[-1]),'.10g') if t else 'invalid'
from pathlib import Path
# Recreate the exact truncated token sequences in the original launch geometry.
# Store temporary continuations locally on the evaluation machine only.
def replay(path):
    spec=root=Path('measure50')
    original=read(root/'mini_gsm50.csv')
    cut=[r for r in original if not int(r['ended'])]
    assert len(original)==1280 and cut
    dest=root/'pending50'
    dest.mkdir(exist_ok=True)
    return {(int(r['item']),r['method']):r for r in cut},dest

@torch.inference_mode()
def main(tag,path):
    assert tag=='mini'
    g.settings();m=Checkpoint(path)
    E=m.param(m.root+'embed_tokens.weight').bfloat16().cuda();head=m.head();norm=k.weights(m);H=k.matrix(m)
    from cal50 import getplans
    layers=[m.layer(i) for i in range(m.cfg.num_hidden_layers)]
    P=getplans(tag)
    B=32;L=1536
    cut,root=replay(path)
    list0=list(corpus('gsm.parquet'));ds=list0[-320:-64]
    seq=[]
    from transformers import AutoTokenizer
    tok0=AutoTokenizer.from_pretrained(path,local_files_only=True)
    for x in ds:
        prompt="Solve the following problem step by step. Write the final numerical answer on a new line starting with ####.\n"+x["question"].strip()
        chat=tok0.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True)
        seq.append(m.tok.encode(chat,add_special_tokens=False).ids)
    assert len(seq)==256 and max(map(len,seq))<512 and len(ds)%B==0
    def finish(gen):
        stop=next((j for j,x in enumerate(gen) if x in (151645,151643)),len(gen))
        text=m.tok.decode(gen[:stop])
        return text,bool(stop<len(gen))
    pos,cs=m.position(torch.zeros(1,L,1,dtype=torch.bfloat16,device='cuda'))
    h=m.h
    mem=torch.zeros(len(layers),2,B,h,L,128,dtype=torch.bfloat16,device='cuda')
    pre=torch.zeros(len(layers),B,h,64,128,dtype=torch.bfloat16,device='cuda')
    at=torch.zeros(1,dtype=torch.long,device='cuda')
    tok=torch.zeros((B,1),dtype=torch.long,device='cuda')
    ts=torch.arange(L,device='cuda')
    for i,l in enumerate(layers):
        def fn(hidden_states,position_embeddings,ii=i,**kw):
            att=layers[ii].self_attn
            q=rotate(att.q_proj(hidden_states).view(B,1,-1,128).transpose(1,2),position_embeddings)
            k0=att.k_proj(hidden_states).view(B,1,h,128).transpose(1,2)
            v0=att.v_proj(hidden_states).view(B,1,h,128).transpose(1,2)
            pre[ii].index_copy_(2,at%64,k0)
            key,val=mem[ii].unbind(0)
            key.index_copy_(2,at,rotate(k0,position_embeddings))
            val.index_copy_(2,at,v0)
            out=F.scaled_dot_product_attention(q,key,val,attn_mask=(ts<=at).view(1,1,1,L),enable_gqa=True)
            return att.o_proj(out.transpose(1,2).flatten(2)),None
        l.self_attn.forward=fn
    def step():
        x=E[tok]
        sub=tuple(t.index_select(1,at) for t in cs)
        for l in layers:x=l(x,position_ids=at.view(1,1),position_embeddings=sub)
        return k.final_logits(x[:,0],m,norm,head).argmax(-1)
    def seal(start,mode):
        sub=tuple(t[:,start:start+64] for t in cs)
        for i,l in enumerate(layers):
            y=pre[i].float()
            b=shift0(y,l.self_attn)
            keys,values=mem[i].unbind(0)
            V=values[:,:,start:start+64].float()
            bits=P[mode][i]
            if start==0:U=reconstruct(y,b,bits)
            else:U=cells((y-b).transpose(-1,-2).unflatten(-1,(-1,32)),bits[None,:,:,None,None])[-1].flatten(-2).transpose(-1,-2)+b
            keys[:,:,start:start+64]=rotate(U.bfloat16(),sub)
            values[:,:,start:start+64]=packed_value(V,H)
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):step()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):out=step()
        g.log('graph ready',tag,torch.cuda.max_memory_allocated()//1048576)
        for start in range(0,len(ds),B):
            prompts=seq[start:start+B]
            lengths=torch.tensor(list(map(len,prompts)),device='cuda')
            prompt=torch.tensor([y+[0]*(L-len(y)) for y in prompts],device='cuda')
            for mode in ['BF','Fixed','Flat','Paired','MSE']:
                pending=[(r,len(list0)-320+start+r) for r in range(B)
                         if (len(list0)-320+start+r,mode) in cut and not (root/f"{len(list0)-320+start+r}_{mode}.npy").exists()]
                if not pending:continue
                end=torch.zeros(B,dtype=torch.bool,device='cuda')
                mem.zero_();pre.zero_();made=[]
                tok[:,0].copy_(prompt[:,0])
                for j in range(L):
                    at.fill_(j);graph.replay()
                    made.append(out.clone())
                    if j%16==15 and j>max(map(len,prompts)):
                        seqs=torch.stack(made,1).tolist()
                        if all(finish(y[len(p)-1:])[1] for y,p in zip(seqs,prompts)):break
                    if j+1==L:break
                    if j%64==63 and mode!='BF':seal(j-63,mode)
                    tok[:,0].copy_(torch.where(lengths>j+1,prompt[:,j+1],out))
                predicted=torch.stack(made,1).tolist()
                for r,item in pending:
                    tokens=predicted[r][len(prompts[r])-1:]
                    text,done=finish(tokens)
                    assert not done and hashlib.sha256(text.encode()).hexdigest()==cut[item,mode]['digest']
                    np.save(root/f"{item}_{mode}.npy",np.asarray(prompts[r]+tokens,dtype=np.int32))
                g.log('replayed',start,mode,len(pending))
if __name__=='__main__':main(*sys.argv[1].split('=',1))
