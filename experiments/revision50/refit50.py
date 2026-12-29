"""Refit official ChanMix and AATC on the same eight template-matched passages as the three width rules. Keep archived fits separate."""
from paired50 import *
import fit41,matched41,shutil
fresh=target/'fits'
fresh.mkdir(exist_ok=True,parents=True)
def calibrate(tag,path):
    fit41.out=matched41.out=fresh
    if not (fresh/f'{tag}_maps41.csv').exists():
        original=fit41.Checkpoint
        class Wrapped(original):
            def ids(self,ds,T,n,offset=0):
                assert ds=='validation' and T==512 and n==8 and offset==0
                return wrap(super().ids(ds,T,n,offset),np.load(target/f'{tag}_plan50.npz')['header'].tolist())
        fit41.Checkpoint=Wrapped
        try:fit41.fit(tag,path)
        finally:fit41.Checkpoint=original
    shutil.copyfile(fresh/f'{tag}_maps41.csv',target/f'{tag}_freshmaps50.csv')
    torch.cuda.empty_cache()

@torch.inference_mode()
def run(tag,path,T,mode):
    g.settings()
    m=Checkpoint(path);H=k.matrix(m)
    maps=getplans(tag)
    meta=np.load(target/f'{tag}_plan50.npz')
    means=torch.tensor(meta['means'],device='cuda')
    tokens=sample(m,meta['header'].tolist(),T)
    short=T==512
    bsz=4 if short else 1
    L=m.cfg.num_hidden_layers;N=len(tokens)
    dest=target/f'{tag}_{mode}{T}_50.csv'
    if dest.exists():return
    E=m.param(m.root+'embed_tokens.weight')
    X=E[tokens[:,:T+128]].bfloat16().cpu()
    pref=X[:,:T].contiguous();base=X[:,T:].contiguous();del X,E
    pos,cs=m.position(base[:1,:1,:1].new_zeros(1,T+128,1).cuda())
    pre=tuple(c[:,:T] for c in cs);suf=tuple(c[:,T:] for c in cs)
    causal=causal_lower_right(128,T+128)
    mask=torch.ones(128,128,dtype=torch.bool,device='cuda').triu(1)
    names=['BF','Paired','ChanMix','AATC','AK','CK']
    cs0=torch.load(fresh/(tag+'_chan41.pt'),map_location='cpu',weights_only=True)
    bits=torch.load(fresh/(tag+'_alloc41.pt'),map_location='cpu',weights_only=True)
    sizes={n:80. for n in names}
    sizes['BF']=512.
    states={n:base.clone() for n in names}
    aa_cost=0
    for i in range(L):
        l=m.layer(i);att=l.self_attn;orig=att.forward
        if mode=='fresh':
            chanunits=cminit(m.cfg,cs0,i,True);units=mod41(m,att,i,tag,bits)
        def predict(hidden_states,position_embeddings,**kw):
            q0,k0,v0,_=components(att,hidden_states,position_embeddings)
            h=F.scaled_dot_product_attention(q0.flatten(1,2).bfloat16(),torch.cat((kk,k0.bfloat16()),2),torch.cat((vv,v0.bfloat16()),2),attn_mask=causal,enable_gqa=True)
            return att.o_proj(h.transpose(1,2).flatten(2)),None
        for j in range(0,N,bsz):
            sl=slice(j,j+bsz)
            x=pref[sl].cuda();u=l.input_layernorm(x)
            q,K,V,_=components(att,u,pre)
            pref[sl].copy_(l(x,position_ids=pos[:,:T],position_embeddings=pre))
            P=prekeys(att,u);bias=A.shift0(P,att)
            pv=packed_value(V,H)
            histories={'BF':(K,V)}
            for rule in names:
                if rule in maps:
                    rec=A.reconstruct(P,bias,maps[rule][i])
                    histories[rule]=(rotate(rec,pre),pv)
                    if rule=='Fixed':first=rec
            ck,cv=cmround(chanunits[0],K),cmround(chanunits[1],V)
            ak,av,sz=aarogram(units,att,u,pre)
            if j==0:aa_cost+=sz//bsz
            histories.update(ChanMix=(ck,cv),AATC=(ak,av),AK=(ak,pv),CK=(ck,pv))
            att.forward=predict
            for name,y in states.items():
                kk,vv=[t.bfloat16() for t in histories[name]]
                y[sl].copy_(l(y[sl].cuda(),position_ids=pos[:,T:],position_embeddings=suf))
            att.forward=orig
            del histories
        del l,att,orig
        if mode=='fresh':del units,chanunits
        if i%4==0:g.log(tag,mode,T,i,torch.cuda.max_memory_allocated()/2**20)
    assert aa_cost==80*T*m.h*L
    norm=k.weights(m);head=m.head()
    rows=[]
    for j,t in enumerate(tokens):
        label=t[T+1:T+129].cuda()
        uid=hashlib.sha256(t.numpy().tobytes()).hexdigest()
        for name,y in states.items():
            pred=k.final_logits(y[j].cuda(),m,norm,head).log_softmax(-1)
            if name=='BF':lp=pred;p=lp.exp()
            kl=(p*(lp-pred)).sum(-1).double().mean()
            hits=(pred.argmax(-1)==label).sum()
            loss=F.nll_loss(pred,label,reduction='none').double().mean()
            assert torch.isfinite(kl+loss)
            rows.append(dict(item=j,panel='Wiki' if j<N//2 else 'GSM',sha=uid,method=name,loss=loss.item(),kl=kl.item(),hits=int(hits),bytes=sizes[name]))
    store50(dest,rows)
    g.log('DONE',tag,mode,T)
if __name__=='__main__':
    name,model=sys.argv[1].split('=',1)
    calibrate(name,model)
    for t in sys.argv[2:] or [512]:
        run(name,model,int(t),'fresh')
