# Long final-quarter likelihood after fully compressed prefill.
from recall39 import *
import causal37,mread37,hashlib
@torch.inference_mode()
def run(tag,path):
    g.settings();m=Checkpoint(path);H=k.matrix(m)
    long29.setup(tag);A.prepare(tag)
    tokens=mread37.batches(m,tag,'Long')
    ids=[*range(6),*range(12,18)]
    tokens=tokens[ids]
    n=len(tokens)
    E=m.param(m.root+'embed_tokens.weight')
    states={mode:E[tokens].bfloat16().contiguous() for mode in ['BF','Axis','Sparse']+(['Mass','First','Raw','D64'] if tag in ('mini','ll') else [])}
    del E
    pos,cs=m.position(torch.zeros((1,8192,1),device='cuda',dtype=torch.bfloat16))
    pre=tuple(z[:,:8128] for z in cs)
    for i in range(m.cfg.num_hidden_layers):
        layer=m.layer(i);att=layer.self_attn
        original=att.forward
        def attention(hidden_states,position_embeddings,**kw):
            q,K,V,_=components(att,hidden_states,position_embeddings)
            convert=cache
            enc=convert(mode,att,hidden_states[:,:8128],q[:,:,:,:8128],K[:,:,:8128],V[:,:,:8128],pre,H,tag,i)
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
            for k0 in range(6143,8191,128):
                logits=k.final_logits(X[j,k0:k0+128].cuda(),m,norm,head)
                losses.append(F.cross_entropy(logits,x[k0+1:k0+129].cuda(),reduction='none').cpu())
            y=torch.cat(losses).double()
            assert len(y)==2048 and torch.isfinite(y).all()
            rows.append(dict(item=ids[j],sha=hashlib.sha256(x.numpy().tobytes()).hexdigest(),mode=mode,loss=y.mean().item(),labels=len(y)))
    save(g.D/'measure39'/f'{tag}_tail39.csv',rows)
    g.log('DONE',tag)
if __name__=='__main__':run(*sys.argv[1].split('=',1))
