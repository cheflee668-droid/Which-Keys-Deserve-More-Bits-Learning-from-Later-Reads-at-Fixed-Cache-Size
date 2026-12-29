"End-to-end 8192-token retrieval with causal block-quantized prefill and full-vocabulary greedy output."
from dense36 import *
from transfer20 import longatt
import long29
def cache(mode,att,X,q,K,v,pre,H,tag,i):
    if mode=='BF':return K.bfloat16(),v.bfloat16()
    pk=prekeys(att,X)
    if mode=='D64':
        d=long29.d
        d.current=i;d.before=pk.bfloat16();d.rope=pre
        return d.defect_keys(tag,P,5.5).bfloat16(),d.defect_values(v,64).bfloat16()
    bias=att.k_proj.bias
    shift=pk.new_zeros(1,pk.size(1),1,128) if bias is None else bias.view(1,-1,1,128).float()
    if mode=='First':
        W=keygrid(pk-shift,'F')+shift
        W[:,:,:64]=anchor(pk,shift)
    else:W=writer(pk,shift,q,pre,'Odds' if mode in ('Joint','Keys') else 'MSE')
    V=(routes(pk,q,pre,v@H,'Joint')[0]@H.T) if mode=='Joint' else value(v,'F',H)
    return rotate(W.bfloat16(),pre).bfloat16(),V.bfloat16()

@torch.inference_mode()
def evaluate(tag,path,modes):
    g.settings();m=Checkpoint(path);H=k.matrix(m)
    if 'D64' in modes:long29.setup(tag)
    source,queries,meta,colors=construct(m,48)
    # 12 prefixes of each source, matching IDs 0..11 and 24..35 of the native-prefill study.
    ids=list(range(12))+list(range(24,36))
    n=len(ids)
    E=m.param(m.root+'embed_tokens.weight')
    ys={mode:E[queries[ids,:16]].bfloat16().contiguous() for mode in modes}
    prefixes={mode:E[source[ids]].bfloat16().contiguous() for mode in modes}
    pos,cs=m.position(torch.zeros((1,P+C,1),device='cuda',dtype=torch.bfloat16))
    pre=tuple(a[:,:P] for a in cs);suf=tuple(a[:,P:] for a in cs)
    mask=causal_lower_right(C,P+C)
    g.log('starting',tag,n,modes)
    for i in range(m.cfg.num_hidden_layers):
        layer=m.layer(i);att=layer.self_attn;original=att.forward
        def run(hidden_states,position_embeddings,**kw):
            nonlocal keybuf,vbuf
            q,K,V,_=components(att,hidden_states,position_embeddings)
            if hidden_states.shape[1]==P:
                keybuf,vbuf=cache(mode,att,hidden_states,q,K,V,pre,H,tag,i)
                out=longatt(q.flatten(1,2).bfloat16(),K.bfloat16(),V.bfloat16(),keybuf,vbuf)
            else:
                y=[]
                for a,b,c in zip(q.flatten(1,2).bfloat16().split(4),K.bfloat16().split(4),V.bfloat16().split(4)):
                    keys=torch.cat((keybuf.expand(len(a),-1,-1,-1),b),2)
                    vals=torch.cat((vbuf.expand(len(a),-1,-1,-1),c),2)
                    y.append(F.scaled_dot_product_attention(a,keys,vals,attn_mask=mask,enable_gqa=True))
                out=torch.cat(y)
            return att.o_proj(out.transpose(1,2).flatten(2)),None
        att.forward=run
        for mode,Y in ys.items():
            prefix=prefixes[mode]
            for j in range(n):
                keybuf=vbuf=None
                prefix[j:j+1].copy_(layer(prefix[j:j+1].cuda(),position_ids=pos[:,:P],position_embeddings=pre))
                Y[j].copy_(layer(Y[j].cuda(),position_ids=pos[:,P:],position_embeddings=suf))
                keybuf=vbuf=None
        att.forward=original
        g.log(tag,'layer',i,torch.cuda.max_memory_allocated()//1048576)
        del layer,att,original,run
    head=m.head();norm=k.weights(m);rows=[]
    for mode,Y in ys.items():
        for j,y in enumerate(Y):
            sha,depths,targets=meta[ids[j]]
            logits=k.final_logits(y[:,-1].cuda(),m,norm,head)
            score=logits[:,colors]
            for b,ans in enumerate(targets):
                rows.append(dict(model=tag,mode=mode,doc=ids[j],sha=sha,depth=depths[b],bin=b,answer=ans,
                    pred=int(score[b].argmax()),correct=int(logits[b].argmax()==colors[ans]),greedy=int(logits[b].argmax()),
                    nll=float(-logits[b].log_softmax(-1)[colors[ans]]),choice=float(-score[b].log_softmax(-1)[ans])))
        g.log(mode,'greedy',sum(t['correct'] for t in rows if t['mode']==mode))
    save(g.D/'measure37'/f'{tag}_causal.csv',rows)
    print('DONE',tag,flush=True)
if __name__=='__main__':evaluate(*sys.argv[1].split('=',1),['BF','First','Keys','Joint','D64'])
