"""Out-of-panel transfer of layer decisions. Same two parents, four exact KV pairs."""
from roll50 import *
from matched41 import causal_lower_right
import os
@torch.inference_mode()
def run(tag,path):
    g.settings();m=Checkpoint(path);H=k.matrix(m)
    meta=np.load(target/f'{tag}_plan50.npz')
    means=torch.tensor(meta['means'],device='cuda')
    # No use of the new targets. Offset 0 is disjoint from the 81,920 panel.
    ids=wrap(torch.cat([m.ids(q,641,64,0) for q in ('test','worked')]),meta['header'].tolist())
    L=m.cfg.num_hidden_layers
    ref=read(target/f'{tag}_layers50.csv')
    def preference(key):
        vals=[np.asarray([float(r[key]) for r in ref if r['method']==name]).reshape(L,128).mean(1) for name in ['Clip4','Gain4']]
        return vals[0]<vals[1]
    full=np.zeros(L,bool);clip=~full
    masks=dict(Gain=full,Clip=clip,Early=np.arange(L)<L//2,Late=np.arange(L)>=L//2,
               Key=preference('key'),Both=preference('both'),KL=preference('attn'))
    # Save time by reusing exactly identical masks.
    shared={}
    use={}
    for name,bits in masks.items():
        use[name]=shared.setdefault(tuple(bits),name)
    Vtypes=['Packed','Native']
    E=m.param(m.root+'embed_tokens.weight')
    x=E[ids[:,:640]].bfloat16().cpu();del E
    pref=x[:,:512].contiguous()
    states={('BF','Native'):x[:,512:].contiguous()}
    for name in list(shared.values()):
        for val in Vtypes:
            if name not in ('Gain','Clip','Early','Late') and val=='Native':continue
            states[name,val]=x[:,512:].contiguous().clone()
    pos,cs=m.position(x[:1].cuda());del x
    pre=tuple(c[:,:512] for c in cs);suf=tuple(c[:,512:] for c in cs)
    mask=causal_lower_right(128,640)
    for i in range(L):
        l=m.layer(i);att=l.self_attn;orig=att.forward
        def predict(hidden_states,position_embeddings,**kw):
            q,K,V,_=components(att,hidden_states,position_embeddings)
            h=F.scaled_dot_product_attention(q.flatten(1,2).bfloat16(),torch.cat((kk,K.bfloat16()),2),torch.cat((vv,V.bfloat16()),2),attn_mask=mask,enable_gqa=True)
            return att.o_proj(h.transpose(1,2).flatten(2)),None
        for j in range(0,128,8):
            sl=slice(j,j+8);X=pref[sl].cuda();U=l.input_layernorm(X)
            q,K,V,_=components(att,U,pre)
            pref[sl].copy_(l(X,position_ids=pos[:,:512],position_embeddings=pre))
            P=prekeys(att,U);pv=packed_value(V,H);pv[:,:,:4]=V[:,:,:4]
            a,b=grids(P,att,means[i])
            keys=[rotate(z.bfloat16(),pre).bfloat16() for z in (a,b)]
            for rec in keys:rec[:,:,:4]=K[:,:,:4]
            att.forward=predict
            for (name,val),state in states.items():
                kk=K.bfloat16() if name=='BF' else keys[int(masks[name][i])]
                vv=V.bfloat16() if val=='Native' else pv
                state[sl].copy_(l(state[sl].cuda(),position_ids=pos[:,512:],position_embeddings=suf))
            att.forward=orig
        del l,att,orig
        if i%4==0:g.log('transfer',tag,i,torch.cuda.max_memory_allocated()/2**20)
    norm=k.weights(m);head=m.head();rows=[]
    for j,t in enumerate(ids):
        y=t[513:].cuda()
        uid=hashlib.sha256(t.numpy().tobytes()).hexdigest()
        scores={}
        for key,state in states.items():
            lp=k.final_logits(state[j].cuda(),m,norm,head).log_softmax(-1)
            if key[0]=='BF':ref=lp;p=ref.exp()
            kl=(p*(ref-lp)).sum(-1).double().mean()
            scores[key]=(F.nll_loss(lp,y,reduction='none').double().mean().item(),kl.item())
        for name,bits in masks.items():
            for val in Vtypes:
                if val=='Native' and name not in ('Gain','Clip','Early','Late'):continue
                loss,kl=scores[use[name],val]
                rows.append(dict(item=j,sha=uid,method=name,value=val,selection='x'+''.join(str(int(z)) for z in bits),
                                 loss=loss,kl=kl,bf=scores['BF','Native'][0]))
    store50(target/f'{tag}_intervene50.csv',rows)
    g.log('DONE',tag)
if __name__=='__main__':run(*sys.argv[1].split('=',1))
