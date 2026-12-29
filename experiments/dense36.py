"""Dense retrieval with 64 records and 16 independently queried suffixes per prefix."""
from trade32 import *
def variants(pk,att,pre,q,v,H):
    bias=att.k_proj.bias
    shift=pk.new_zeros(1,pk.size(1),1,128) if bias is None else bias.view(1,-1,1,128).float()
    choice,f,a,_=decision(pk,shift,q,pre,'Odds')
    raw=pk.unflatten(2,(-1,64)).transpose(-1,-2)
    mse=lambda y:(raw-y.bfloat16().float()).square().mean(-1,True)
    def keybuf(y):
        u=reassemble(y)
        u[:,:,:64]=anchor(pk,shift)
        return rotate(u,pre).bfloat16()
    fixed=value(v,'F',H).bfloat16()
    adaptive=(routes(pk,q,pre,v@H,'Joint')[0]@H.T).bfloat16()
    K=keybuf(torch.where(choice,a,f))
    return {'Joint':(K,adaptive),'Keys':(K,fixed),'Min':(keybuf(torch.where(mse(a)<mse(f),a,f)),fixed),'First':(keybuf(f),fixed)}
from torch.nn.attention.bias import causal_lower_right
import hashlib,random
P=8128
C=64
palette='red blue green black white yellow pink brown purple orange'.split()
def construct(m,n):
    encode=lambda s:m.tok.encode(s,add_special_tokens=False).ids
    colors=[encode('is '+s)[-1] for s in palette]
    assert all(encode('is '+s)==encode('is')+[c] for s,c in zip(palette,colors))
    base=torch.cat([m.ids(ds,P+C,n//2,0) for ds in ('test','worked')])
    queries=[];meta=[]
    for j,doc in enumerate(base):
        rng=random.Random(598632+j)
        keys=rng.sample(range(100000,1000000),64)
        codes=[rng.randrange(10) for _ in keys]
        chosen=[4*b+rng.randrange(4) for b in range(16)]
        slots=[]
        for i,(key0,s) in enumerate(zip(keys,codes)):
            pos=128+124*i+rng.randrange(64)
            ids=encode(f'\nThe secret color for ticket {key0} is {palette[s]}.\n')
            assert len(ids)<60
            doc[pos:pos+len(ids)]=torch.tensor(ids)
            slots.append(pos)
        pre=doc[:P].contiguous()
        fingerprint=hashlib.sha256(pre.numpy().tobytes()).hexdigest()
        questions=[]
        for u in chosen:
            ids=encode(f'\nFind the secret color for ticket {keys[u]} in the text above. Answer with the color only.\nThe secret color for ticket {keys[u]} is')
            assert len(ids)<64
            x=torch.tensor(encode('\n')*64+ids)[-64:]
            assert len(x)==64
            questions.append(x)
        queries.append(torch.stack(questions+[doc[P:]]))
        meta.append((fingerprint,[slots[u] for u in chosen],[codes[u] for u in chosen]))
    return base[:,:P].contiguous(),torch.stack(queries),meta,colors
@torch.inference_mode()
def test(tag,path,n,modes):
    assert n%2==0
    g.settings();m=Checkpoint(path);H=k.matrix(m)
    assert m.cfg.max_position_embeddings>=P+C
    if 'D64' in modes:
        import long29
        long29.setup(tag)
        d=long29.d
    source,queries,meta,colors=construct(m,n)
    E=m.param(m.root+'embed_tokens.weight')
    prefix=E[source].bfloat16().contiguous()
    init=E[queries].bfloat16().contiguous()
    ys={mode:init.clone() for mode in modes}
    pos,cs=m.position(torch.zeros((1,P+C,1),device='cuda',dtype=torch.bfloat16))
    pre=tuple(a[:,:P] for a in cs);suf=tuple(a[:,P:] for a in cs)
    mask=causal_lower_right(C,P+C)
    g.log('starting',tag,n,modes)
    for i in range(m.cfg.num_hidden_layers):
        layer=m.layer(i);att=layer.self_attn;original=att.forward
        for j in range(n):
            x=prefix[j:j+1].cuda()
            norm=layer.input_layernorm(x)
            pk=prekeys(att,norm)
            v=att.v_proj(norm).view(1,P,m.h,128).transpose(1,2).float()
            qproj=att.q_proj(norm).view(1,P,m.h*m.g,128)
            if hasattr(att,'q_norm'):qproj=att.q_norm(qproj)
            qr=rotate(qproj.transpose(1,2),pre).view(1,m.h,m.g,P,128).float()
            cache=variants(pk,att,pre,qr,v,H)
            del norm,qr,qproj
            prefix[j:j+1].copy_(layer(x,position_ids=pos[:,:P],position_embeddings=pre))
            del x
            val=value(v,'F',H).bfloat16()
            def readout(hidden_states,position_embeddings,**kw):
                q,s,tval,_=components(att,hidden_states,position_embeddings)
                y=[]
                for q1,k1,v1 in zip(q.flatten(1,2).bfloat16().split(3),s.bfloat16().split(3),tval.bfloat16().split(3)):
                    K=torch.cat([keybuf.expand(len(q1),-1,-1,-1),k1],2)
                    V=torch.cat([vbuf.expand(len(q1),-1,-1,-1),v1],2)
                    out=F.scaled_dot_product_attention(q1,K,V,attn_mask=mask,enable_gqa=True)
                    y.append(out)
                return att.o_proj(torch.cat(y).transpose(1,2).flatten(2)),None
            att.forward=readout
            for mode,Y in ys.items():
                if mode in cache:
                    keybuf,vbuf=cache[mode]
                elif mode=='BF':
                    keybuf=rotate(pk.bfloat16(),pre).bfloat16()
                    vbuf=v.bfloat16()
                elif mode=='D64':
                    d.current=i;d.before=pk.bfloat16();d.rope=pre
                    keybuf=d.defect_keys(tag,P,5.5).bfloat16()
                    vbuf=d.defect_values(v,64).bfloat16()
                else:
                    keybuf=key(pk,att,pre,mode).bfloat16()
                    vbuf=val
                Y[j].copy_(layer(Y[j].cuda(),position_ids=pos[:,P:],position_embeddings=suf))
                del keybuf,vbuf
            att.forward=original
            del pk,v,val,readout,cache
        if i%3==0:g.log(tag,'layer',i,torch.cuda.max_memory_allocated()//1048576)
        del layer,att,original
    head=m.head();norm=k.weights(m);rows=[]
    for mode,Y in ys.items():
        for j,y in enumerate(Y):
            sha,depths,targets=meta[j]
            logits=k.final_logits(y[:-1,-1].cuda(),m,norm,head)
            y0=k.final_logits(y[-1,:-1].cuda(),m,norm,head)
            cont=F.cross_entropy(y0,queries[j,-1,1:].cuda()).item()
            score=logits[:,colors]
            for b,ans in enumerate(targets):
                rows.append(dict(model=tag,mode=mode,doc=j,sha=sha,depth=depths[b],bin=b,answer=ans,
                    pred=int(score[b].argmax()),correct=int(logits[b].argmax()==colors[ans]),greedy=int(logits[b].argmax()),
                    nll=float(-logits[b].log_softmax(-1)[colors[ans]]),choice=float(-score[b].log_softmax(-1)[ans]),tail=cont))
        g.log(mode,'greedy',sum(t['correct'] for t in rows if t['mode']==mode),'choice',sum(t['pred']==t['answer'] for t in rows if t['mode']==mode))
    save(g.D/'measure36'/f'{tag}_dense36.csv',rows)
if __name__=='__main__':test(*sys.argv[1].split('=',1),48,['First','Keys','Min','Joint','D64'])
