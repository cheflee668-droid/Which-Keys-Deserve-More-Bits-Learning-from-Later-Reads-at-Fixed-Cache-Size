# Long final-quarter likelihood after fully compressed prefill.
from krecall39 import *
import causal37,mread37,hashlib
@torch.inference_mode()
def run(tag,path,L):
    g.settings();m=Checkpoint(path);H=k.matrix(m)
    long29.setup(tag);A.prepare(tag)
    assert m.cfg.max_position_embeddings>=32768
    tokens=torch.cat([m.ids(ds,32768,6,0) for ds in ('test','worked')])[:,-L:].contiguous()
    causal37.P=L-64
    ids=list(range(len(tokens)))
    tokens=tokens[ids]
    n=len(tokens)
    E=m.param(m.root+'embed_tokens.weight')
    states={mode:E[tokens].bfloat16().contiguous() for mode in ['BF','First','Raw','Mass','KIVI','D64']}
    del E
    pos,cs=m.position(torch.zeros((1,L,1),device='cuda',dtype=torch.bfloat16))
    pre=tuple(z[:,:L-64] for z in cs)
    for i in range(m.cfg.num_hidden_layers):
        layer=m.layer(i);att=layer.self_attn
        original=att.forward
        def attention(hidden_states,position_embeddings,**kw):
            q,K,V,_=components(att,hidden_states,position_embeddings)
            convert=cache
            enc=convert(mode,att,hidden_states[:,:L-64],q[:,:,:,:L-64],K[:,:,:L-64],V[:,:,:L-64],pre,H,tag,i)
            y=longatt(q.flatten(1,2).bfloat16(),K.bfloat16(),V.bfloat16(),*enc)
            return att.o_proj(y.transpose(1,2).flatten(2)),None
        att.forward=attention
        for mode,X in states.items():
            for j in range(n):
                X[j:j+1].copy_(layer(X[j:j+1].cuda(),position_ids=pos,position_embeddings=cs))
        att.forward=original
        g.log(tag,'layer',i,torch.cuda.max_memory_allocated()//1048576)
        del original,att,layer
    head=m.head();norm=k.weights(m);rows=[]
    for j,x in enumerate(tokens):
        for mode,X in states.items():
            losses=[]
            for k0 in range(L-2049,L-1,128):
                logits=k.final_logits(X[j,k0:k0+128].cuda(),m,norm,head)
                losses.append(F.cross_entropy(logits,x[k0+1:k0+129].cuda(),reduction='none').cpu())
            y=torch.cat(losses).double()
            assert len(y)==2048 and torch.isfinite(y).all()
            rows.append(dict(item=ids[j],length=L,endhash=hashlib.sha256(x[-2048:].numpy().tobytes()).hexdigest(),sha=hashlib.sha256(x.numpy().tobytes()).hexdigest(),mode=mode,loss=y.mean().item(),labels=len(y)))
    save(g.D/'measure39'/f'{tag}_span{L}x39.csv',rows)
    g.log('DONE',tag)
if __name__=='__main__':
    import gc
    tag,path=sys.argv[1].split('=',1)
    for length in (32768,8192):
        if not (g.D/'measure39'/f'{tag}_span{length}x39.csv').exists():
            run(tag,path,length)
            gc.collect();torch.cuda.empty_cache()
