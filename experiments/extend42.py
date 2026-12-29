"""Greedy answer audit. Right-ragged prompt forcing, fixed physical positions, no attention to padding."""
from score40 import *
import plan38 as A, re, hashlib
from scale_study import corpus
def numeric(s):
    t=re.findall(r'[-+]?(?:\d+(?:\.\d+)?|\.\d+)',s.replace(',',''))
    return format(float(t[-1]),'.10g') if t else 'invalid'
@torch.inference_mode()
def main(tag,path):
    assert tag in ('ll','mis')
    g.settings();m=Checkpoint(path)
    E=m.param(m.root+'embed_tokens.weight').bfloat16().cuda();head=m.head();norm=k.weights(m);H=k.matrix(m)
    assert 'lm_head.weight' in m.idx
    layers=[m.layer(i) for i in range(m.cfg.num_hidden_layers)]
    P=A.loadplan(tag);P.update(load40(tag))
    B=int(os.getenv('GBS','16'));L=1536
    ds=list(corpus('gsm.parquet'))[-64:]
    seq=[]
    demo="Question: Maya has 8 roses and buys 3 more. How many roses does she have?\nAnswer: She has 8 + 3 = 11 roses.\n#### 11\n\nQuestion: Five bags contain 6 apples each. Four apples are eaten. How many remain?\nAnswer: There are 5 * 6 = 30 apples. After 4 are eaten, 30 - 4 = 26 remain.\n#### 26\n\n"
    for t0 in ds:
        ins=demo+'Question: '+t0['question'].strip()+'\nAnswer:'
        seq.append([m.cfg.bos_token_id]+m.tok.encode(ins,add_special_tokens=False).ids)
    assert max(map(len,seq))<500 and len(ds)%B==0
    def finish(gen):
        stop=next((j for j,x in enumerate(gen) if x==m.cfg.eos_token_id),len(gen))
        text=m.tok.decode(gen[:stop])
        r=re.search(r'(?:\n+\s*(?:Question:|Q:)|(?<=\d)\n\n|####[^\n]*\n)',text)
        if r:text=text[:r.end() if '####' in r.group() else r.start()]
        return text, bool(r or stop<len(gen))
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
        dest=g.D/'measure42'/(tag+'_extend42.csv')
        old=read(g.D/'measure42'/(tag+'_gsm42.csv'))
        cases=[t for t in old if t['ended']=='0']
        assert len(cases)<=B
        prompts=[seq[int(t['item'])] for t in cases]+[seq[0]]*(B-len(cases))
        lengths=torch.tensor(list(map(len,prompts)),device='cuda')
        prompt=torch.tensor([y+[0]*(L-len(y)) for y in prompts],device='cuda')
        made=[]
        tok[:,0].copy_(prompt[:,0])
        def multi(start):
            sub=tuple(t[:,start:start+64] for t in cs)
            for i,l in enumerate(layers):
                y=pre[i].float()
                b=shift0(y,l.self_attn)
                keys,values=mem[i].unbind(0)
                for r,rec in enumerate(cases):
                    if rec['method']=='BF':continue
                    bits=P[rec['method']][i];u=y[r:r+1]
                    if start==0:U=reconstruct(u,b,bits)
                    else:U=cells((u-b).transpose(-1,-2).unflatten(-1,(-1,32)),bits[None,:,:,None,None])[-1].flatten(-2).transpose(-1,-2)+b
                    keys[r:r+1,:,start:start+64]=rotate(U.bfloat16(),sub)
                V=values[:,:,start:start+64]
                recon=value(V.float(),'F',H).bfloat16()
                for r,rec in enumerate(cases):
                    if rec['method']!='BF':V[r].copy_(recon[r])
        for j in range(L):
            at.fill_(j);graph.replay();made.append(out.clone())
            if j%64==63:multi(j-63)
            if j+1<L:tok[:,0].copy_(torch.where(lengths>j+1,prompt[:,j+1],out))
        replay=torch.stack(made,1).tolist();rows=[]
        for r,prev in enumerate(cases):
            gen=replay[r][len(prompts[r])-1:]
            mode=prev['method']
            assert hashlib.sha256(m.tok.decode(gen).encode()).hexdigest()==prev['digest'],(r,mode)
            g.log('prefix verified',r,mode)
            savevars=mem,pre,tok,ts,cs,L,B
            B=1;L=8192
            mem=F.pad(mem[:,:,r:r+1],(0,0,0,L-1536))
            pre=pre[:,:1]
            _,cs=m.position(torch.zeros(1,L,1,dtype=torch.bfloat16,device='cuda'))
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
                return k.final_logits(x[0],m,norm,head).argmax(-1).tolist()
            rounds=0
            for offset in range(1536,L,64):
                prefix=[gen[-1]]
                while True:
                    d=next((i for i in range(1,min(len(gen)-24,1200)+1) if gen[-24:]==gen[-24-i:-i]),1)
                    draft=prefix+(gen[-d:]*64)[:64-len(prefix)]
                    pred=verify(draft,offset);rounds+=1
                    assert pred[:len(prefix)-1]==prefix[1:]
                    for u in range(len(prefix)-1,64):
                        token=pred[u]
                        gen.append(token);prefix.append(token)
                        if token==m.cfg.eos_token_id or (u<63 and token!=draft[u+1]):break
                    if len(prefix)==65 or token==m.cfg.eos_token_id:break
                response,finished=finish(gen)
                if finished:break
                if mode!='BF':seal(offset,mode)
                if offset%1024==0:g.log('extension',r,offset,rounds)
            ans=numeric(response)
            rows.append(dict(item=prev['item'],method=mode,original=prev['digest'],limit=L,verified_steps=rounds,tokens=len(gen),ended=int(finished),pred=ans,correct=int(finished and ans==prev['answer']),digest=hashlib.sha256(response.encode()).hexdigest()))
            mem,pre,tok,ts,cs,L,B=savevars
            save(dest.with_suffix('.progress'),rows)
            g.log('completed',r,len(gen),finished,rounds)
        dest.with_suffix('.progress').replace(dest)
        print('DONE',tag)
if __name__=='__main__':main(*sys.argv[1].split('=',1))
