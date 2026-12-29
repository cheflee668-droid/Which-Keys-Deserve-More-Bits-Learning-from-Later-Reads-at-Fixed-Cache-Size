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
    assert torch.cuda.device_count()==2
    torch.cuda.set_per_process_memory_fraction(.235,1)
    with torch.cuda.device(1):
        last=[m.layer(i) for i in range(23,32)]
    layers=[m.layer(i) for i in range(23)]+last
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
    dev=[0]*23+[1]*9
    mem=[torch.zeros((2,B,h,L,128),dtype=torch.bfloat16,device=d) for d in dev]
    pre=[torch.zeros((B,h,64,128),dtype=torch.bfloat16,device=d) for d in dev]
    pmap=[P,{key:v.to(1) for key,v in P.items()}]
    poscs=[cs,tuple(t.to(1) for t in cs)]
    hh=[H,H.to(1)]
    loc=[torch.zeros(1,dtype=torch.long,device=d) for d in range(2)]
    tok=torch.zeros((B,1),dtype=torch.long,device='cuda')
    ts=[torch.arange(L,device=d) for d in range(2)]
    inter=torch.zeros((B,1,4096),device=1,dtype=torch.bfloat16)
    endx=torch.zeros_like(inter,device=0)
    for i,l in enumerate(layers):
        def fn(hidden_states,position_embeddings,ii=i,**kw):
            att=layers[ii].self_attn
            q=rotate(att.q_proj(hidden_states).view(B,1,-1,128).transpose(1,2),position_embeddings)
            k0=att.k_proj(hidden_states).view(B,1,h,128).transpose(1,2)
            v0=att.v_proj(hidden_states).view(B,1,h,128).transpose(1,2)
            at=loc[dev[ii]]
            pre[ii].index_copy_(2,at%64,k0)
            key,val=mem[ii].unbind(0)
            key.index_copy_(2,at,rotate(k0,position_embeddings))
            val.index_copy_(2,at,v0)
            out=F.scaled_dot_product_attention(q,key,val,attn_mask=(ts[dev[ii]]<=at).view(1,1,1,L),enable_gqa=True)
            return att.o_proj(out.transpose(1,2).flatten(2)),None
        l.self_attn.forward=fn
    def step(d):
        if d==2:return k.final_logits(endx[:,0],m,norm,head).argmax(-1)
        x=inter if d else E[tok];at=loc[d]
        sub=tuple(t.index_select(1,at) for t in poscs[d])
        for l in (last if d else layers[:23]):x=l(x,position_ids=at.view(1,1),position_embeddings=sub)
        return x
    def seal(start,mode):
        sub=tuple(t[:,start:start+64] for t in cs)
        for i,l in enumerate(layers):
            sub=tuple(t[:,start:start+64] for t in poscs[dev[i]])
            y=pre[i].float()
            b=shift0(y,l.self_attn)
            keys,values=mem[i].unbind(0)
            V=values[:,:,start:start+64].float()
            if mode=='First':
                U=keygrid(y-b,'F')+b
                if start==0:U=anchor(y,b)
            else:
                bits=pmap[dev[i]][mode][i]
                if start==0:U=reconstruct(y,b,bits)
                else:U=cells((y-b).transpose(-1,-2).unflatten(-1,(-1,32)),bits[None,:,:,None,None])[-1].flatten(-2).transpose(-1,-2)+b
            keys[:,:,start:start+64]=rotate(U.bfloat16(),sub)
            values[:,:,start:start+64]=value(V,'F',hh[dev[i]]).bfloat16()
    charts=[];outputs=[]
    for d in [0,1,2]:
        with torch.cuda.device(d%2):
            st=torch.cuda.Stream();st.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st):
                for _ in range(3):step(d)
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=st):result=step(d)
            torch.cuda.synchronize()
            charts.append(graph);outputs.append(result)
    out=outputs[-1]
    def replay(j):
        loc[0].fill_(j);loc[1].fill_(j)
        charts[0].replay();inter.copy_(outputs[0],non_blocking=True)
        with torch.cuda.device(1):charts[1].replay()
        endx.copy_(outputs[1],non_blocking=True);charts[2].replay()
    with torch.cuda.device(0):
        g.log('graph ready',tag,torch.cuda.max_memory_allocated()//1048576)
        dest=g.D/'measure42'/(tag+'_gsm42.csv')
        tmp=dest.with_suffix('.progress')
        rows=read(tmp) if tmp.exists() else []
        for start in range(0,len(ds),B):
            prompts=seq[start:start+B]
            lengths=torch.tensor(list(map(len,prompts)),device='cuda')
            prompt=torch.tensor([y+[0]*(L-len(y)) for y in prompts],device='cuda')
            for mode in ['BF','First','Flat','Mass','Raw','Weighted']:
                if any(r['method']==mode and int(r['item'])==start for r in rows):continue
                end=torch.zeros(B,dtype=torch.bool,device='cuda')
                for mm in mem+pre:mm.zero_()
                made=[]
                tok[:,0].copy_(prompt[:,0])
                for j in range(L):
                    replay(j)
                    made.append(out.clone())
                    if j%16==15 and j>max(map(len,prompts)):
                        seqs=torch.stack(made,1).tolist()
                        if all(finish(y[len(p)-1:])[1] for y,p in zip(seqs,prompts)):break
                    if j+1==L:break
                    if j%64==63 and mode!='BF':seal(j-63,mode)
                    tok[:,0].copy_(torch.where(lengths>j+1,prompt[:,j+1],out))
                for r,res in enumerate(torch.stack(made,1).tolist()):
                    gen=res[len(prompts[r])-1:]
                    text,done=finish(gen)
                    gold=numeric(ds[start+r]['answer'].split('####')[-1])
                    ans=numeric(text)
                    rows.append(dict(item=start+r,method=mode,prompt=len(prompts[r]),tokens=len(m.tok.encode(text,add_special_tokens=False).ids),ended=int(done),answer=gold,pred=ans,correct=int(ans==gold),digest=hashlib.sha256(text.encode()).hexdigest(),sha=hashlib.sha256(str(prompts[r]).encode()).hexdigest(),marked=int('####' in text)))
                g.log('batch',start,mode,sum(int(x['correct']) for x in rows[-B:]),max(int(x['tokens']) for x in rows[-B:]),torch.cuda.max_memory_allocated()//1048576)
                save(tmp,rows)
        assert len(rows)==64*6
        tmp.replace(dest)
        print('DONE',tag)
if __name__=='__main__':main(*sys.argv[1].split('=',1))
