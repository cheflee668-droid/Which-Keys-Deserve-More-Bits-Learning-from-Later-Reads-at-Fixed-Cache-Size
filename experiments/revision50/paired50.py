"""Same-prompt, same-target audit of key interventions and whole KV codecs."""
from roll50 import *
from codec29 import cast
import kivi39,hqq39,long29,os,time
from paired30 import alternatives

def centroid(P,bias,first):
    # One set of four E4 centroids per 64 values. Same first record as Fixed.
    y=(P[:,:,64:]-bias).transpose(-1,-2).unflatten(-1,(-1,64))
    low,high=y.aminmax(dim=-1,keepdim=True)
    levels=low+(high-low)*torch.arange(4,device=y.device)/3
    def assign(q):
        bd=(q[...,1:]+q[...,:-1])*.5
        a,b,c=bd.split(1,-1)
        return (y>a).long()+(y>b).long()+(y>c).long()
    for step in range(4):
        z=assign(levels)
        count=torch.zeros_like(levels).scatter_add_(-1,z,torch.ones_like(y))
        sums=torch.zeros_like(levels).scatter_add_(-1,z,y)
        levels=torch.where(count>0,sums/count.clamp_min(1),levels)
    q=cast(levels)
    x=q.gather(-1,assign(q)).flatten(-2).transpose(-1,-2)+bias
    return torch.cat([first[:,:,:64],x.bfloat16()],2)

def sample(m,head,T):
    n=64 if T==512 else 20
    offset=81920 if T==512 else 0
    return wrap(torch.cat([m.ids(t,T+129,n,offset) for t in ('test','worked')]),head)

def diagnostic(att,H0,q,k0,v0,K,V,options,mask,take):
    # At every target, use the same reference query, current keys and values.
    Q=q.flatten(1,2)*(128**-.5)
    def lift(x):return x.repeat_interleave(q.shape[2],dim=1)
    def logits(x):
        z=Q@lift(x).transpose(-1,-2)
        return torch.cat([z,tail],-1)
    tail=(Q@lift(k0).transpose(-1,-2)).masked_fill(mask,-torch.inf)
    lp=logits(K).log_softmax(-1)
    prob=lp.exp()
    def project(probs,v):
        val=lift(torch.cat([v,v0],2))
        return F.linear((probs@val).transpose(1,2).flatten(2),att.o_proj.weight.float())
    ref=project(prob,V)
    scale=ref.square().mean((1,2)).clamp_min(1e-15)
    rows={}
    for name in take:
        x,y=options[name]
        shift=Q@lift(x.float()-K).transpose(-1,-2)
        delta=torch.cat([shift,torch.zeros_like(tail)],-1)
        lz=torch.logsumexp(lp+delta,-1)
        kl=lz-(prob*delta).sum(-1)
        r=(lp+delta).softmax(-1)
        mse=(x.float()-K).square().mean((1,2,3))
        key=(project(r,V)-ref).square().mean((1,2))/scale
        both=(project(r,y.float())-ref).square().mean((1,2))/scale
        tv=(r-prob).abs().sum(-1).mean((1,2))*.5
        rows[name]=torch.stack([kl.mean((1,2)),mse,key,both,tv],-1)
    return rows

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
    fixed=['Fixed','Paired','MSE','Flat','Means']
    inspect=['Gain4','Clip4','Gain0','Clip0','Repair4','Shift4']
    extra=['Head','Layer','Pool','Uniform3','Pool3','Uniform4','Pool4']
    public=['KIVI','HQQ','D64','ChanMix','MixKVQ','AATC','AK','CK','PMV','MKV']
    if mode=='grid':
        names=['BF']+fixed+inspect+extra
    elif mode=='codec':
        names=['BF','Paired']+public
    elif mode=='long':
        names=['BF']+fixed+['Gain4','Clip4','Head','Pool']
    else:raise ValueError(mode)
    if mode=='codec':
        cs0=torch.load(out/(tag+'_chan41.pt'),map_location='cpu',weights_only=True)
        bits=torch.load(out/(tag+'_alloc41.pt'),map_location='cpu',weights_only=True)
        mx=mxinit(m.cfg,T=T)
        if not short:mx2=mxinit(m.cfg,2,14,T)
        long29.setup(tag);d=long29.d
    states={n:base.clone() for n in names}
    sizes={n:80. for n in names}
    sizes['BF']=512.
    if mode=='codec':
        depth=m.cfg.num_hidden_layers;small=(520*depth+15875)//15876
        sizes['MixKVQ']=1024/T+39920/512+(0 if short else (depth-small)*15876/T/depth)
        sizes['PMV']=76.;sizes['MKV']=sizes['MixKVQ']+4.
    else:
        for n in names:
            if n in inspect and n.endswith('4'):sizes[n]+=2048/T
            if n in extra and n[-1] in '34':sizes[n]=16*(3+int(n[-1]))
    stats=[]
    aa_cost=0
    for i in range(L):
        l=m.layer(i);att=l.self_attn;orig=att.forward
        if mode=='codec':
            chanunits=cminit(m.cfg,cs0,i,True);units=mod41(m,att,i,tag,bits)
        def predict(hidden_states,position_embeddings,**kw):
            q0,k0,v0,_=components(att,hidden_states,position_embeddings)
            if name=='BF' and mode=='grid':
                obs=diagnostic(att,H,q0,k0,v0,K,V,histories,mask,inspect+['Paired','MSE','Flat','Fixed','Means'])
                stats.append(torch.stack(list(obs.values())).cpu())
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
            if mode=='codec':
                mk,mv=mxround(mx2,q,K,V,2) if not short and i<depth-small else mxround(mx,q,K,V)
                ck,cv=cmround(chanunits[0],K),cmround(chanunits[1],V)
                ak,av,sz=aarogram(units,att,u,pre)
                if j==0:aa_cost+=sz//bsz
                d.current=i;d.before=P.bfloat16();d.rope=pre
                dk=d.defect_keys(tag,T,5.5);dv=d.defect_values(V,64)
                histories.update(KIVI=(kivi39.encode(K,True),kivi39.encode(V,False)),HQQ=(hqq39.encode(K,True),hqq39.encode(V,False)),
                    D64=(dk,dv),MixKVQ=(mk,mv),ChanMix=(ck,cv),AATC=(ak,av),AK=(ak,pv),CK=(ck,pv),PMV=(histories['Paired'][0],mv),MKV=(mk,pv))
            else:
                histories['Means']=(rotate(centroid(P,bias,first),pre),pv)
                left,right=grids(P,att,means[i])
                vals=pv.clone();vals[:,:,:4]=V[:,:,:4]
                if mode=='grid':
                    z=grouped(P);lo,hi=z.aminmax(dim=-1,keepdim=True)
                    ext=(z==lo)|(z==hi)
                    repairs=[torch.where(restored(a),left,right) for a in (ext,ext.roll(13,-1))]
                for name in inspect:
                    if name not in names:continue
                    if name in ('Repair4','Shift4'):x=repairs[int(name=='Shift4')]
                    else:x=left if name.startswith('Gain') else right
                    key=rotate(x.bfloat16(),pre).bfloat16()
                    if name.endswith('4'):key[:,:,:4]=K[:,:,:4]
                    histories[name]=(key,vals if name.endswith('4') else pv)
            att.forward=predict
            for name,y in states.items():
                kk,vv=[t.bfloat16() for t in histories[name]]
                y[sl].copy_(l(y[sl].cuda(),position_ids=pos[:,T:],position_embeddings=suf))
            att.forward=orig
            del histories
        del l,att,orig
        if mode=='codec':del units,chanunits
        if i%4==0:g.log(tag,mode,T,i,torch.cuda.max_memory_allocated()/2**20)
    if mode=='codec':assert aa_cost==80*T*m.h*L
    if mode=='grid':
        ds=inspect+['Paired','MSE','Flat','Fixed','Means']
        metrics=torch.stack(stats).reshape(L,-1,len(ds),bsz,5).transpose(1,2).flatten(2,3).numpy()
        rows=[dict(layer=i,item=j,method=name,attn=a,mse=b,key=c,both=d,tv=t) for i,arr in enumerate(metrics)
              for name,method in zip(ds,arr) for j,(a,b,c,d,t) in enumerate(method)]
        store50(target/f'{tag}_layers50.csv',rows)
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
if __name__=='__main__':run(*sys.argv[1].split('=',1),int(sys.argv[2]),sys.argv[3])
