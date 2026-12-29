"""Greedy answer audit. Right-ragged prompt forcing, fixed physical positions, no attention to padding."""
from plan38 import *
import plan38 as A, re, hashlib
from scale_study import corpus
def numeric(s):
    t=re.findall(r'[-+]?(?:\d+(?:\.\d+)?|\.\d+)',s.replace(',',''))
    return format(float(t[-1]),'.10g') if t else 'invalid'
@torch.inference_mode()
def main(tag,path):
    assert tag=='mini'
    g.settings();m=Checkpoint(path)
    E=m.head();norm=k.weights(m);H=k.matrix(m)
    assert 'lm_head.weight' not in m.idx
    layers=[m.layer(i) for i in range(m.cfg.num_hidden_layers)]
    P=A.loadplan(tag)
    B=16;L=1024
    ds=list(corpus('gsm.parquet'))[-64:]
    seq=[]
    for t0 in ds:
        ins='<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n'+t0['question'].strip()+'\nSolve step by step. End your answer with #### followed by a number.<|im_end|>\n<|im_start|>assistant\n'
        seq.append(m.tok.encode(ins,add_special_tokens=False).ids)
    assert max(map(len,seq))<300
    eos=m.tok.token_to_id('<|im_end|>');eot=m.tok.token_to_id('<|endoftext|>')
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
        return k.final_logits(x[:,0],m,norm,E).argmax(-1)
    def seal(start,mode):
        sub=tuple(t[:,start:start+64] for t in cs)
        for i,l in enumerate(layers):
            y=pre[i].float()
            b=shift0(y,l.self_attn)
            keys,values=mem[i].unbind(0)
            V=values[:,:,start:start+64].float()
            if mode=='First':
                U=keygrid(y-b,'F')+b
                if start==0:U=anchor(y,b)
            else:
                bits=P[mode][i]
                if start==0:U=reconstruct(y,b,bits)
                else:U=cells((y-b).transpose(-1,-2).unflatten(-1,(-1,32)),bits[None,:,:,None,None])[-1].flatten(-2).transpose(-1,-2)+b
            keys[:,:,start:start+64]=rotate(U.bfloat16(),sub)
            values[:,:,start:start+64]=value(V,'F',H).bfloat16()
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):step()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):out=step()
        g.log('graph ready',tag,torch.cuda.max_memory_allocated()//1048576)
        rows=[]
        for start in (0,48):
            prompts=seq[start:start+B]
            lengths=torch.tensor(list(map(len,prompts)),device='cuda')
            prompt=torch.tensor([y+[0]*(L-len(y)) for y in prompts],device='cuda')
            for mode in ['First']:
                end=torch.zeros(B,dtype=torch.bool,device='cuda')
                mem.zero_();pre.zero_();made=[]
                tok[:,0].copy_(prompt[:,0])
                for j in range(L):
                    at.fill_(j);graph.replay()
                    made.append(out.clone())
                    end|=(j+1>=lengths)&((out==eos)|(out==eot))
                    if j%16==15 and bool(end.all()):break
                    if j+1==L:break
                    if j%64==63 and mode!='BF':seal(j-63,mode)
                    tok[:,0].copy_(torch.where(lengths>j+1,prompt[:,j+1],out))
                r=10 if start==0 else 9
                gen=torch.stack(made,1)[r,len(prompts[r])-1:].tolist()
                old=read(g.D/'measure38'/'mini_gsm38.csv')
                prev=next(x for x in old if x['method']=='First' and int(x['item'])==start+r)
                assert hashlib.sha256(m.tok.decode(gen).encode()).hexdigest()==prev['digest']
                seal(L-64,mode)
                # Reuse only the audited first 1024 positions of this sequence.
                # The suspended graph and its original storage stay alive.
                savevars=mem,pre,tok,ts,cs,L,B
                B=1;L=33024
                mem=F.pad(mem[:,:,r:r+1],(0,0,0,L-1024))
                pre=pre[:,:1]
                _,cs=m.position(torch.zeros(1,L,1,dtype=torch.bfloat16,device='cuda'))
                limit=32768+len(prompts[r])-1
                finished=False
                from torch.nn.attention.bias import causal_lower_right
                def verify(candidate,offset):
                    x=E[torch.tensor([candidate],device='cuda')]
                    trig=tuple(c[:,offset:offset+64] for c in cs)
                    mask=causal_lower_right(64,offset+64)
                    for ii,layer in enumerate(layers):
                        hidden_states=layer.input_layernorm(x)
                        att=layer.self_attn
                        q=rotate(att.q_proj(hidden_states).view(1,64,-1,128).transpose(1,2),trig)
                        k0=att.k_proj(hidden_states).view(1,64,h,128).transpose(1,2)
                        pre[ii].copy_(k0)
                        key,val=mem[ii].unbind(0)
                        key[:,:,offset:offset+64].copy_(rotate(k0,trig))
                        val[:,:,offset:offset+64].copy_(att.v_proj(hidden_states).view(1,64,h,128).transpose(1,2))
                        y=F.scaled_dot_product_attention(q,key[:,:,:offset+64],val[:,:,:offset+64],attn_mask=mask,enable_gqa=True)
                        x=x+att.o_proj(y.transpose(1,2).flatten(2))
                        x=x+layer.mlp(layer.post_attention_layernorm(x))
                    return k.final_logits(x[0],m,norm,E).argmax(-1).tolist()
                rounds=0
                for start0 in range(1024,limit,64):
                    prefix=[gen[-1]]
                    while True:
                        # Find a recent repeated suffix, draft, and validate each next token.
                        d=next((i for i in range(1,min(len(gen)-24,1024)+1) if gen[-24:]==gen[-24-i:-i]),1)
                        proposed=(gen[-d:]*64)[:64-len(prefix)]
                        draft=prefix+proposed
                        pred=verify(draft,start0)
                        rounds+=1
                        assert pred[:len(prefix)-1]==prefix[1:]
                        for u in range(len(prefix)-1,min(64,limit-start0)):
                            token=pred[u]
                            if token in [eos,eot]:
                                finished=True;break
                            gen.append(token)
                            prefix.append(token)
                            if u<63 and token!=draft[u+1]:break
                        if finished or len(prefix)==65 or len(gen)>=32768:break
                    if finished or len(gen)>=32768:break
                    seal(start0,mode)
                    if start0%1024==0:g.log('check',start+r,len(gen),rounds)
                g.log('checked',start+r,len(gen),finished,rounds)
                mem,pre,tok,ts,cs,L,B=savevars
                s=m.tok.decode(gen)
                ans=numeric(s)
                rows.append(dict(item=start+r,tokens=len(gen),eos=int(finished),answer=prev['answer'],pred=ans,correct=int(prev['answer']==ans),prefix=prev['digest'],digest=hashlib.sha256(s.encode()).hexdigest()))
                save(g.D/'mini_verified_tmp.csv',rows)
        save(g.D/'measure38'/'mini_checked38.csv',rows)
        g.log('DONE',tag)
if __name__=='__main__':main(*sys.argv[1].split('=',1))
