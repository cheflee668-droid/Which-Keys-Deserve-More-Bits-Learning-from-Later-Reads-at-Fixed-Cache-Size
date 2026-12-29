"""Greedy answer audit. Right-ragged prompt forcing, fixed physical positions, no attention to padding."""
from score40 import *
import numpy as np
from matched41 import packed_value
import plan38 as A, re, hashlib
from scale_study import corpus
def numeric(s):
    t=re.findall(r'[-+]?(?:\d+(?:\.\d+)?|\.\d+)',s.replace(',',''))
    return format(float(t[-1]),'.10g') if t else 'invalid'
@torch.inference_mode()
def main(tag,path):
    assert tag=='mini'
    g.settings();m=Checkpoint(path)
    E=m.param(m.root+'embed_tokens.weight').bfloat16().cuda();head=m.head();norm=k.weights(m);H=k.matrix(m)
    from cal50 import getplans
    layers=[m.layer(i) for i in range(m.cfg.num_hidden_layers)]
    P=getplans(tag)
    from replay50 import replay
    cut,root=replay(path)
    subset=sorted(cut.keys())
    L=int(os.getenv('MAX_CONTEXT','8192'));B=len(subset)
    prompts=[np.load(root/f"{i}_{mode}.npy").tolist() for i,mode in subset]
    assert all(len(z)==1537 for z in prompts)
    codes=torch.stack([P['Fixed' if mode=='BF' else mode] for i,mode in subset])
    use=torch.tensor([mode!='BF' for i,mode in subset],device='cuda').view(-1,1,1,1)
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
            bits=codes[:,i]
            N=63 if start==0 else 32
            z=y-b
            buf=z[:,:,1:] if start==0 else z
            U=cells(buf.transpose(-1,-2).unflatten(-1,(-1,N)),bits[:,:,:,None,None])[-1].flatten(-2).transpose(-1,-2)+b
            if start==0:U=torch.cat([y[:,:,:1],U],2)
            block=slice(start,start+64)
            keys[:,:,block]=torch.where(use,rotate(U.bfloat16(),sub),keys[:,:,block])
            values[:,:,block]=torch.where(use,packed_value(V,H),values[:,:,block])
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):step()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):out=step()
        g.log('graph ready',tag,torch.cuda.max_memory_allocated()//1048576)
        mem.zero_();pre.zero_()
        prompt=torch.tensor(prompts,device='cuda')
        made=[]
        for j in range(L):
            at.fill_(j)
            if j<1537:tok[:,0].copy_(prompt[:,j])
            graph.replay()
            if j>=1536:
                made.append(out.clone())
                tok[:,0].copy_(out)
            if j%64==63:
                if made and all(finish(y)[1] for y in torch.stack(made,1).tolist()):break
                seal(j-63,None)
            if j%512==511:g.log('step',j)
        rows=[]
        for (i,mode),hist,generation in zip(subset,prompts,torch.stack(made,1).tolist()):
            row=cut[i,mode]
            ids=hist[int(row['prompt']):]
            assert hashlib.sha256(m.tok.decode(ids).encode()).hexdigest()==row['digest']
            text,done=finish(ids+generation)
            ans=numeric(text)
            rows.append(dict(item=i,method=mode,sha=row['sha'],pred=ans,ended=int(done),correct=int(ans==row['answer']),prefix=row['digest'],digest=hashlib.sha256(text.encode()).hexdigest(),tokens=len(m.tok.encode(text,add_special_tokens=False).ids)))
        save(root.parent/f"mini_extended{L}_50.csv",rows)
        g.log('DONE',tag,len(rows))
if __name__=='__main__':main(*sys.argv[1].split('=',1))
