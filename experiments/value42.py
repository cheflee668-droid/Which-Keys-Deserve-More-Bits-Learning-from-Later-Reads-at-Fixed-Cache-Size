"""Sealed-prompt controls and full-vocabulary forward KL under the same scorer."""
from matched41 import *
from mixkvq.quantization import unpack_tensor
target=root/'measure42'
def groupstats(y):return y.double().mean().item()
def plain(v,span):
    z=v.half().unflatten(-1,(-1,span))
    a,b=z.aminmax(dim=-1,keepdim=True)
    s=(b-a).clamp_min(1e-5)/3
    c=((z-a)/s).clamp_(0,3).round_()
    return (c*s+a).flatten(-2).bfloat16()
def process(tag,T,tokens,m,main,fresh=False):
    H=k.matrix(m)
    plans={**A.loadplan(tag),**load40(tag)}
    cs0=torch.load(out/(tag+'_chan41.pt'),map_location='cpu',weights_only=True)
    bits=torch.load(out/(tag+'_alloc41.pt'),map_location='cpu',weights_only=True)
    bsz=1 if T>512 else 4
    assert len(tokens)%bsz==0
    E=m.param(m.root+'embed_tokens.weight')
    pref=E[tokens[:,:T]].bfloat16().contiguous()
    short=T==512;check=short and tag=='q25'

    y=E[tokens[:,T:T+128]].bfloat16().contiguous()
    names=['BF','Paired','MXV','Rot128','Id64','Rot64','Id32','NoV','Upper','Lower']
    bad=torch.zeros((),device='cuda',dtype=torch.long)
    count=0
    check=False
    states={key:y.clone() for key in names};del E,y
    pos,cs=m.position(pref[:1,:,:1].new_zeros(1,T+128,1).cuda())
    pre=tuple(c[:,:T] for c in cs);suf=tuple(c[:,T:] for c in cs)
    mask=causal_lower_right(128,T+128)
    explicit=torch.arange(T+128,device='cuda')[None,:]<=torch.arange(T,T+128,device='cuda')[:,None]
    depth=m.cfg.num_hidden_layers;small=(520*depth+15875)//15876
    mx=mxinit(m.cfg,T=T);h4=1 if short else 8
    shared=mxinit(m.cfg,1,h4,T)
    if not short:mx2=mxinit(m.cfg,2,14,T)
    cap=80*T*m.h*depth;mc=aa_cost=0
    for i in range(depth):
        layer=m.layer(i);att=layer.self_attn
        if not fresh:
            chanunits=cminit(m.cfg,cs0,i,True);units=mod41(m,att,i,tag,bits)
        lk={s:pack.pairmap(torch.full_like(plans['Mass'][i],2) if s=='First' else plans['Mass' if s=='Paired' else s][i]) for s in names if s in ('First','Paired','Raw','Flat','Weighted')}
        orig=att.forward
        def predict(hidden_states,position_embeddings,**kw):
            q,K,V,_=components(att,hidden_states,position_embeddings)
            kk,vv=hist
            head=F.scaled_dot_product_attention(q.flatten(1,2).bfloat16(),torch.cat([kk,K.bfloat16()],2),torch.cat([vv,V.bfloat16()],2),attn_mask=(explicit if name=='MxMask' else mask),enable_gqa=True)
            return att.o_proj(head.transpose(1,2).flatten(2)),None
        for j in range(0,len(tokens),bsz):
            sl=slice(j,j+bsz)
            if check:full[sl].copy_(layer(full[sl].cuda(),position_ids=pos,position_embeddings=cs))
            X=pref[sl].cuda();U=layer.input_layernorm(X)
            q,K,V,_=components(att,U,pre)
            pref[sl].copy_(layer(X,position_ids=pos[:,:T],position_embeddings=pre))
            layer.self_attn.forward=predict
            P=prekeys(att,U);bias=A.shift0(P,att)
            pv=packed_value(V,H)
            _,mv=mxround(mx,q,K,V)
            va=plain(V,128)
            bad+=(va!=mv).sum();count+=mv.numel()
            kb=K.bfloat16();vb=V.bfloat16()
            rec=pack.slow(P,bias,lk['Paired'],True)
            kk=rotate(pack.unpack38(rec,bias,lk['Paired'],True),pre).bfloat16()
            def hv(span):return (plain(V@H,span).float()@H.T).bfloat16()
            histories=dict(BF=(kb,vb),Paired=(kk,pv),MXV=(kk,va),Rot128=(kk,hv(128)),Id64=(kk,plain(V,64)),Rot64=(kk,hv(64)),Id32=(kk,packed_value(V,torch.eye(128,device='cuda'))),NoV=(kk,torch.zeros_like(vb)),Upper=(kk,pv if i<depth//2 else va),Lower=(kk,va if i<depth//2 else pv))
            for name,seq in states.items():
                hist=histories[name]
                seq[sl].copy_(layer(seq[sl].cuda(),position_ids=pos[:,T:],position_embeddings=suf))
            layer.self_attn.forward=orig
            del histories,hist
        del layer,att,orig
        if not fresh:del units,chanunits
        if i%4==0:g.log('cache',tag,T,i,torch.cuda.max_memory_allocated()//1048576)
    assert int(bad)==0,int(bad)
    costs=dict(BF=cap*32//5,MXV=cap*19//20,Rot128=cap*19//20,NoV=cap//2,Upper=cap*39//40,Lower=cap*39//40)
    head=m.head();norm=k.weights(m)
    rows=[];parts=[]
    for j,tok in enumerate(tokens):
        label=tok[T+1:T+129].cuda()
        panel=('New' if fresh else '')+('Wiki' if j<len(tokens)//2 else 'GSM')
        idx=j%(len(tokens)//2)
        uid=hashlib.sha256(tok.numpy().tobytes()).hexdigest()
        if check:
            cats=[]
            for x in label.tolist():
                text=m.tok.decode([x])
                cats.append(0 if any(c.isdigit() for c in text) else 1 if any(c.isalpha() for c in text) else 2)
            cats=torch.tensor(cats,device='cuda')
        for name,X in states.items():
            logits=k.final_logits(X[j].cuda(),m,norm,head)
            losses=F.cross_entropy(logits,label,reduction='none')
            lp=logits.log_softmax(-1)
            if name=='BF':
                base=lp;native=base.exp();loss0=losses
            kl=(native*(base-lp)).sum(-1)
            assert losses.isfinite().all() and kl.isfinite().all()
            rows.append(dict(panel=panel,item=idx,sha=uid,method=name,n=128,loss=groupstats(losses),kl=groupstats(kl),top=int((base.argmax(-1)==lp.argmax(-1)).sum()),hits=int((lp.argmax(-1)==label).sum()),prefixbytes=costs.get(name,cap),cap=cap,checked=count,mismatches=int(bad)))
            if check:
                for n,key in enumerate(['digit','word','other']):
                    sel=cats==n
                    parts.append(dict(panel=panel,item=idx,sha=uid,method=name,kind=key,n=int(sel.sum()),loss=losses[sel].double().sum().item(),kl=kl[sel].double().sum().item(),saving=(loss0-losses)[sel].double().sum().item()))
    def dump(k,r):
        fn=target/(tag+'_'+k+'42.csv')
        save(fn.with_suffix('.part'),r);fn.with_suffix('.part').replace(fn)
    dump(main,rows)
    if parts:dump(main+'groups',parts)
    g.log('DONE',tag,main)
@torch.inference_mode()
def study(tag,path):
    assert tag=='q25'
    g.settings();m=Checkpoint(path)
    for offset,name in [(81920,'value'),(20000,'valnew')]:
        tokens=torch.cat([m.ids(t,641,64,offset) for t in ('test','worked')])
        process(tag,512,tokens,m,name,True)
if __name__=='__main__':study(*sys.argv[1].split('=',1))
