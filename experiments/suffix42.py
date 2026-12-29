"""Sealed-prompt controls and full-vocabulary forward KL under the same scorer."""
from matched41 import *
from mixkvq.quantization import unpack_tensor
target=root/'measure42'
def mxshared(m,Q,K,V,h4):
    # Preserve the released codes. Strip channel padding from complete words by storing
    # each channel across groups of eight tokens. Restore and verify before reconstruction.
    keys=[];total=0
    for q,k,v in zip(Q,K,V):
        m.free_seq(9);m.allocate_slot(9)
        m.ingest_prefill(9,0,k[None].half(),v[None].half(),q.flatten(0,1)[None].half())
        st=m.state[0][0]
        assert st.idx_fp16.shape[-1]==1 and st.idx_int4.shape[-1]==h4
        total+=sum(getattr(st,attr).nbytes for attr in st.__slots__ if torch.is_tensor(getattr(st,attr)) and attr not in ('hist_k_int4','hist_k_int2') and not attr.startswith('hist_v_'))
        for b,c,packed in [(4,h4,st.hist_k_int4),(2,127-h4,st.hist_k_int2)]:
            unpacked=unpack_tensor(packed,b,pack_dim=3)[0,:,:,:c].int()
            H,T,C=unpacked.shape
            r=8//b
            sh=(torch.arange(r,device=k.device)*b).byte()
            buf=(unpacked.byte().view(H,T//r,r,C)<<sh[None,None,:,None]).sum(2,dtype=torch.uint8)
            recovered=((buf[:,:,None,:]>>sh[None,None,:,None])&((1<<b)-1)).reshape(H,T,C)
            assert torch.equal(recovered.int(),unpacked)
            total+=buf.nbytes
        a,_=m._reconstruct(0,0,st)
        keys.append(a)
    return torch.cat(keys).bfloat16(),total
def groupstats(y):
    # source partitions at the tokenizer, separate numerals, line breaks, and other tokens
    return y.double().mean().item()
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
    if check:full=E[tokens[:,:T+128]].bfloat16().contiguous()
    y=E[tokens[:,T:T+128]].bfloat16().contiguous()
    names=['BF','Paired','First','Raw','Flat','Weighted','ChanMix','MixKVQ','AATC','CK','MK','AK']
    if check:names+=['MXKonly','MXVonly','MXplusV','PairedKmxV','MxMask']
    if fresh:names=['BF','First','Paired','MixKVQ','MXKonly','MXVonly','MXplusV','PairedKmxV','MxMask']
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
            mk,mv=mxround(mx2,q,K,V,2) if not short and i<depth-small else mxround(mx,q,K,V)
            kb=K.bfloat16();vb=V.bfloat16()
            histories=dict(BF=(kb,vb),MixKVQ=(mk,mv))
            if not fresh:
                ck,cv=cmround(chanunits[0],K),cmround(chanunits[1],V)
                ak,av,sz=aarogram(units,att,U,pre)
                mm,sz2=mxshared(shared,q,K,V,h4)
                if j==0:
                    mc+=sz2//bsz;aa_cost+=sz//bsz
                histories.update(ChanMix=(ck,cv),AATC=(ak,av),CK=(ck,pv),AK=(ak,pv),MK=(mm,pv))
            for key,L in lk.items():
                rec=pack.slow(P,bias,L,True)
                assert rec.nbytes==P.numel()*5//16
                pk=pack.unpack38(rec,bias,L,True)
                histories[key]=(rotate(pk,pre).bfloat16(),pv)
            if check:histories.update(MXKonly=(mk,vb),MXVonly=(kb,mv),MXplusV=(mk,pv),PairedKmxV=(histories['Paired'][0],mv),MxMask=(mk,mv))
            for name,seq in states.items():
                hist=histories[name]
                seq[sl].copy_(layer(seq[sl].cuda(),position_ids=pos[:,T:],position_embeddings=suf))
            layer.self_attn.forward=orig
            del histories,hist
        del layer,att,orig
        if not fresh:del units,chanunits
        if i%4==0:g.log('cache',tag,T,i,torch.cuda.max_memory_allocated()//1048576)
    if not fresh:
        assert aa_cost==cap
        assert 0<=.5*cap-mc<cap*.005,(mc,cap)
        assert mc==m.h*depth*(1024+T*(270+2*h4)//8+T//128*127*4)
    if check:states['Full']=full[:,T:].contiguous()
    mxc=(1024+39920*T//512)*m.h*depth+(0 if short else (depth-small)*m.h*15876)
    mxv=T*36*m.h*depth
    costs=dict(BF=cap*32//5,Full=cap*32//5,MixKVQ=mxc,MxMask=mxc,MK=mc+cap//2,MXKonly=mxc-mxv+cap*16//5,MXVonly=mxv+cap*16//5,MXplusV=mxc-mxv+cap//2,PairedKmxV=cap//2+mxv)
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
            rows.append(dict(panel=panel,item=idx,sha=uid,method=name,n=128,loss=groupstats(losses),kl=groupstats(kl),top=int((base.argmax(-1)==lp.argmax(-1)).sum()),hits=int((lp.argmax(-1)==label).sum()),prefixbytes=costs.get(name,cap),cap=cap))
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
def work42(tag,path,name):
    g.settings();m=Checkpoint(path)
    T=8064 if name=='long' else 512
    n=10 if T>512 else 64
    offset={'common':81920,'long':123000,'new':20000}[name]
    tokens=torch.cat([m.ids(t,T+129,n,offset) for t in ('test','worked')])
    process(tag,T,tokens,m,name,name=='new')
