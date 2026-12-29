"""Rolling Exam decoding under the normal prompt opening of each checkpoint."""
from cal50 import *
from codec29 import grouped,restored,choose
import sweep31 as sw

def grids(P,att,mean):
    beta=att.k_proj.bias
    center=beta.view(-1,128).float() if beta is not None else mean
    off=center[None,:,None,None,:].expand(1,-1,1,2,128).flatten(-2).unsqueeze(-1)
    y=grouped(P)
    a=choose(y,off,'best',0)[0]
    b=choose(y,off,'fit',0)[0]
    return restored(a),restored(b)

@torch.inference_mode()
def exam(tag,path):
    g.settings()
    m=Checkpoint(path)
    H=k.matrix(m)
    maps=getplans(tag)
    meta=np.load(target/f'{tag}_plan50.npz')
    means=torch.tensor(meta['means'],device='cuda')
    seq=torch.cat([x for x,_ in held(m,tag,'text')])
    ids=wrap(seq,meta['header'].tolist())
    assert len(ids)==128
    E=m.param(m.root+'embed_tokens.weight')
    X=E[ids].bfloat16().cpu();del E
    pos,cs=m.position(X[:1].cuda())
    sub=tuple(t[:,:448] for t in cs)
    mask=k.mask8(512,'cuda')
    names=['BF','Fixed','Paired','Flat','MSE','Gain4','Clip4']
    states={n:X.clone() for n in names}
    for i in range(m.cfg.num_hidden_layers):
        l=m.layer(i);att=l.self_attn;orig=att.forward
        def forward(hidden_states,position_embeddings,**kw):
            q,K,V,_=components(att,hidden_states,position_embeddings)
            P=prekeys(att,hidden_states)[:,:,:448]
            pv=packed_value(V[:,:,:448],H)
            if name in maps:
                y=A.reconstruct(P,A.shift0(P,att),maps[name][i])
            else:
                y=grids(P,att,means[i])[int(name=='Clip4')].bfloat16()
                y[:,:,:4]=P[:,:,:4]
                pv[:,:,:4]=V[:,:,:4]
            pk=rotate(y,sub).bfloat16()
            a=F.scaled_dot_product_attention(q.flatten(1,2).bfloat16(),torch.cat((pk,K.bfloat16()),2),torch.cat((pv,V.bfloat16()),2),attn_mask=mask,enable_gqa=True)
            return att.o_proj(a.transpose(1,2).flatten(2)),None
        for name,state in states.items():
            att.forward=orig if name=='BF' else forward
            for x in state.split(8):
                x.copy_(l(x.cuda(),position_ids=pos,position_embeddings=cs))
        att.forward=orig
        del l,att,orig
        if i%4==0:g.log('rolling',tag,i,torch.cuda.max_memory_allocated()/2**20)
    head=m.head();norm=k.weights(m);rows=[]
    for j,t in enumerate(ids):
        uid=hashlib.sha256(t.numpy().tobytes()).hexdigest()
        for name,state in states.items():
            loss=kl=hits=0.
            for start in (64,288):
                stop=min(start+224,511)
                y=t[start+1:stop+1].cuda()
                def scores(st):return k.final_logits(st[j,start:stop].cuda(),m,norm,head).log_softmax(-1)
                pred=scores(state)
                ref=pred if name=='BF' else scores(states['BF'])
                loss+=float(F.nll_loss(pred,y,reduction='sum'))
                kl+=float((ref.exp()*(ref-pred)).sum(-1).double().sum())
                hits+=int((pred.argmax(-1)==y).sum())
                del pred,ref
            rows.append(dict(item=96+j,sha=uid,method=name,n=447,loss=loss/447,kl=kl/447,hits=int(hits)))
    store50(target/f'{tag}_exam50.csv',rows)
    g.log('DONE',tag)
if __name__=='__main__':exam(*sys.argv[1].split('=',1))
