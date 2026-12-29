"""Four-step unrestricted greedy exact match. No answer tokens supplied after the prompt."""
import random,string,hashlib
from controls24 import *
from model21 import Standard,components
from mp_short import enc
import controls24 as C
import torch.nn.functional as F
def dataset(m,tag,N,T):
    # The first 45,056 validation tokens are reserved for calibration or unused.
    from large_models import pq
    raw='\n\n'.join(pq.read_table(g.D/'validation-00000-of-00001.parquet',columns=['text'])['text'].to_pylist())
    pool=enc(m.tok,raw)[49152:]
    assert T%64==0 and len(pool)>T and N%4==0
    conv=lambda x:enc(m.tok,x)
    for item in range(N):
        rng=random.Random(80241+item)
        records=rng.sample(range(1000,10000),17)
        values=rng.sample(range(1000,10000),17)
        chosen=[1,5,10,15][item%4]
        key=records[chosen]
        query=f"What is the four-digit access code of locker {key}? Reply with the four digits only."
        intro="Several locker records are hidden in the text. Find the requested code.\n\n"
        if tag=='q25':
            head=conv("<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\n"+intro)
            end=conv("\n\n"+query+"<|im_end|>\n<|im_start|>assistant\n")
        elif tag=='mis':
            head=[1]+conv("[INST] "+intro)
            end=conv("\n\n"+query+" [/INST] ")
        else:raise ValueError(tag)
        off=(item*9241)%(len(pool)-T)
        ids=list(pool[off:off+T])
        ids[:len(head)]=head
        ids[-len(end):]=end
        for i,(r,v) in enumerate(zip(records,values)):
            line=conv(f"\n\nThe access code of locker {r} is {v}.\n\n")
            pos=round(T*(i+1)/18)
            if i==chosen:loc=pos
            ids[pos:pos+len(line)]=line
        gold=conv(str(values[chosen]))
        assert len(ids)==T and len(gold)==4 and len(line)<T/18
        yield torch.tensor([ids]),(item,loc,gold,hashlib.sha256(str(ids).encode()).hexdigest())
@torch.inference_mode()
def run(tag,path,T,N,names):
    g.settings()
    C.TAG=tag;m=Standard(path);H=k.matrix(m)
    assert T+4<=m.cfg.max_position_embeddings
    import center24 as ct
    ct.TAG=tag
    ct.centers=torch.load(g.D/(tag+"_static24.pt"),map_location="cpu",weights_only=True).cuda().float()
    A=ct.extended(read(g.D/(tag+'_cal21.csv')))
    src=list(dataset(m,tag,N,T))
    E=m.param(m.root+'embed_tokens.weight')
    pos,cs=m.position(torch.zeros((1,T+4,1),device='cuda',dtype=torch.bfloat16))
    nt=k.weights(m)
    target=g.D/f'{tag}_cneedle24_{T}.csv'
    table=read(target) if target.exists() else []
    for name in names:
        if name in {row['method'] for row in table}:continue
        states=[E[ix].bfloat16() for ix,_ in src]
        history=[]
        for i in range(m.cfg.num_hidden_layers):
            l=m.layer(i);att=l.self_attn
            native=att.forward
            configs=[ct.configure(A[name],i,s,m.h) for s in 'kv']
            pair=[]
            def fn(hidden_states,position_embeddings,**kw):
                q,K,V,_=components(att,hidden_states,position_embeddings)
                qc=q.flatten(1,2).bfloat16()
                a,b=[ct.decode(j,conf,H).bfloat16() for j,conf in zip((K,V),configs)]
                out=t.longatt(qc,K.bfloat16(),V.bfloat16(),a,b)
                pair.append(torch.stack([a,b]).cpu())
                return att.o_proj(out.transpose(1,2).flatten(2)),None
            att.forward=fn
            for st in states:
                st.copy_(l(st.cuda(),position_ids=pos[:,:T],position_embeddings=tuple(s[:,:T] for s in cs)))
            att.forward=native
            history.append(torch.cat(pair,1));del pair,att,l,fn,native
            if i%8==0:g.log(tag,name,T,'prefill',i,torch.cuda.max_memory_allocated()//1048576)
        last=torch.cat([x[:,-1:] for x in states]).cuda()
        del states
        head=m.head()
        ans=[]
        for step in range(4):
            new=k.final_logits(last[:,0],m,nt,head).argmax(-1).cpu()
            ans.append(new)
            g.log(tag,name,'generated',step+1)
            if step==3:break
            hid=E[new[:,None]].cuda().bfloat16()
            for i in range(m.cfg.num_hidden_layers):
                l=m.layer(i);att=l.self_attn
                native=att.forward
                def decode(hidden_states,position_embeddings,**kw):
                    q,K,V,_=components(att,hidden_states,position_embeddings)
                    kv=torch.cat([history[i].cuda(),torch.stack([K,V]).bfloat16()],dim=-2)
                    history[i]=kv.cpu()
                    out=F.scaled_dot_product_attention(q.flatten(1,2).bfloat16(),kv[0],kv[1],enable_gqa=True)
                    return att.o_proj(out.transpose(1,2).flatten(2)),None
                att.forward=decode
                hid=l(hid,position_ids=pos[:,T+step:T+step+1],position_embeddings=tuple(s[:,T+step:T+step+1] for s in cs))
                att.forward=native;del l,att,decode,native
            last=hid
        answers=torch.stack(ans,-1).tolist()
        for (_, (item,loc,gold,dig)),pred in zip(src,answers):
            table.append(dict(method=name,item=item,tokens=T,location=loc,gold='|'.join(map(str,gold)),greedy='|'.join(map(str,pred)),correct=int(pred==gold),prefix=sum(1 for i in range(4) if pred[:i+1]==gold[:i+1]),digest=dig))
        k.record(target,table)
        g.log('saved',name,sum(r['correct'] for r in table[-N:]),N)
        del history,head
    g.log('DONE',tag,T)
if __name__=='__main__':run(*sys.argv[1].split('=',1),int(sys.argv[2]),int(sys.argv[3]),sys.argv[4:])
