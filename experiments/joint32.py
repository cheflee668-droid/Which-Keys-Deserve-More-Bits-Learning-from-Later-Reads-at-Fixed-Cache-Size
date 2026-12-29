'''32,768 positions. Common native prefill. One answer per independent suffix.'''
from trade32 import *
def variants(pk,att,pre,q,v,H):
    bias=att.k_proj.bias
    shift=torch.zeros((1,pk.size(1),1,128),device=pk.device) if bias is None else bias.view(1,-1,1,128).float()
    result={m:[] for m in ['Odds','Rank','MSE','sinkK']}
    mixed=[];plain=[]
    for j in range(0,P,1024):
        data=pk[:,:,j:j+1024]
        choose,f,a,fields=decision(data,shift,q[:,:,:,j:j+1024],pre,'Odds',offset=j)
        local=tuple(z[:,j:j+data.size(2)].clone() for z in pre)
        # Use the original phase offset, and the true key positions for each chunk.
        probs_local=probe(rotprobe(q[:,:,:,j:j+1024],tuple(z[:,64:65,None,:] for z in pre)),rotate(data.bfloat16(),local).float()).softmax(-1)
        import trade32
        trade32.probs=lambda *args:probs_local
        u=v[:,:,j:j+1024]@H
        mixed.append((routes(data,q,pre,u,'Joint')[0]@H.T).bfloat16())
        plain.append((routes(data,q,pre,u,'vRank')[0]@H.T).bfloat16())
        orig=data.unflatten(2,(-1,64)).transpose(-1,-2)
        de=(orig-f.bfloat16().float()).square()
        rank=de.mean(-1,True).argsort(dim=-2,descending=True,stable=True).argsort(-2)<choose.sum(-2,True)
        mse=(orig-a.bfloat16().float()).square().sum(-1,True)<de.sum(-1,True)
        first=anchor(data,shift) if j==0 else None
        for m,mask in [('Odds',choose),('Rank',rank),('MSE',mse),('sinkK',None)]:
            out=reassemble(f if mask is None else torch.where(mask,a,f))
            if j==0:out[:,:,:64]=first
            result[m].append(out)
    keys={m:rotate(torch.cat(v,2),pre).bfloat16() for m,v in result.items()}
    both=torch.cat(mixed,2)
    return {'Joint':(keys['Odds'],both),'vOnly':(keys['sinkK'],both),'vRank':(keys['Odds'],torch.cat(plain,2))}
from torch.nn.attention.bias import causal_lower_right
import hashlib,random
P=32704
C=64
palette='red blue green black white yellow pink brown purple orange'.split()
def construct(m,n):
    encode=lambda s:m.tok.encode(s,add_special_tokens=False).ids
    colors=[encode('is '+s)[-1] for s in palette]
    assert all(encode('is '+s)==encode('is')+[c] for s,c in zip(palette,colors))
    base=torch.cat([m.ids(ds,P+C,n//2,0) for ds in ('validation','test')])
    queries=[];meta=[]
    for j,doc in enumerate(base):
        rng=random.Random(40731+j)
        keys=rng.sample(range(100000,1000000),32)
        codes=[rng.randrange(10) for _ in keys]
        chosen=[4*b+rng.randrange(4) for b in range(8)]
        slots=[]
        for i,(key0,s) in enumerate(zip(keys,codes)):
            pos=512+990*i+rng.randrange(196)
            ids=encode(f'\nThe secret color for ticket {key0} is {palette[s]}.\n')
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
    save(g.D/f'{tag}_joint32.csv',rows)
if __name__=='__main__':test(*sys.argv[1].split('=',1),int(sys.argv[2]),sys.argv[3:])
