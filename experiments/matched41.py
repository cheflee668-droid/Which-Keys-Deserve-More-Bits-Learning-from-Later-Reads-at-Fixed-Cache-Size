"""Score new suffixes after a single 512-token native prompt. No suffix labels at calibration."""
from fit41 import *
from codecs41 import cminit,cmround,mxinit,mxround
import pack38 as pack,fit21,hashlib
from torch.nn.attention.bias import causal_lower_right
def packed_value(v,H):
    z=fit21.groups(v@H,False)
    codes,lo,hi=fit21.split(z,.95)
    meta=pack.e4(torch.cat([lo,hi],-1))
    labels=pack.labelbytes(codes.flatten(-2).byte())
    assert meta.nbytes+labels.nbytes==v.numel()*5//16
    a,b=meta.view(torch.float8_e4m3fn).float().chunk(2,-1)
    c=torch.stack([(labels.int()>>(2*j))&3 for j in range(4)],-1).flatten(-2)
    return (fit21.restore((c.view_as(codes)*((b-a)/3)+a).flatten(-2),False)@H.T).bfloat16()
def pack_signed(q,w):
    # Serialize signed codes by channel and bit plane; tokens are a multiple of eight.
    B,T,D=q.shape
    n=w.long().sum().item()
    dim=torch.arange(D,device=q.device).repeat_interleave(w.long(),output_size=n)
    bit=(torch.arange(n,device=q.device)-(w.cumsum(0)-w)[dim]).int()
    planes=((q.int()[...,dim]>>bit)&1).byte().view(B,T//8,8,n)
    offsets=torch.arange(8,device=q.device,dtype=torch.uint8)[None,None,:,None]
    buf=(planes<<offsets).sum(2,dtype=torch.uint8)
    bits=((buf[:,:,None,:]>>offsets)&1).reshape(B,T,n).int()
    r=torch.zeros_like(q,dtype=torch.int32)
    r.scatter_add_(-1,dim[None,None,:].expand(B,T,n),bits<<bit)
    sign=1<<(w.int()-1).clamp_min(0)
    r=(r^sign)-sign
    assert torch.equal(r.float(),q.float())
    return r.float(),buf.nbytes
def mod41(m,att,i,tag,bits):
    params=torch.load(out/(tag+'_L%02d.pt'%i),map_location='cpu',weights_only=True)
    ng=m.h//min(m.h,4)
    modules=[]
    for side in 'kv':
        proj=getattr(att,side+'_proj')
        unit=HL([m.h*128//ng]*ng,proj.in_features,proj.out_features,bias=proj.bias is not None)
        state,sc=params[side];unit.load_state_dict(state)
        unit=unit.cuda()
        w=bits[lname(i,side)].cuda()
        unit.configure_per_dim_quantization(w,scaling_type='factored',channelwise_scalings=sc.cuda())
        modules.append((unit,w))
    return modules
def aarogram(units,att,X,cs):
    B,T,_=X.shape;decoded=[];size=0
    for unit,w in units:
        Y=unit.project_to_latent(X.float())
        c,alpha=unit.quantize_with_per_dim_bitwidths(Y)
        c,cost=pack_signed(c,w)
        alpha=alpha.half()
        size+=cost+alpha.nbytes
        y=unit.dequantize_with_per_dim_bitwidths(c,alpha.float(),target_dtype=torch.float32)
        decoded.append(unit.reconstruct(y).bfloat16().view(B,T,-1,128))
    k0,v0=decoded
    if hasattr(att,'k_norm'):k0=att.k_norm(k0)
    return rotate(k0.transpose(1,2),cs).bfloat16(),v0.transpose(1,2),size
@torch.inference_mode()
def work(tag,path,long=False,tuned=False):
    g.settings()
    m=Checkpoint(path); H=k.matrix(m)
    plans=A.loadplan(tag)
    cs0=torch.load(out/(tag+'_chan41.pt'),map_location='cpu',weights_only=True)
    bits=torch.load(out/(tag+'_alloc41.pt'),map_location='cpu',weights_only=True)
    T=8064 if long else 512
    n=10 if long else int(os.environ.get("N41","64"))
    bsz=1 if long else int(os.environ.get("B41","4"))
    assert n%bsz==0
    tokens=torch.cat([m.ids(t,T+129,n,123000 if long else 81920) for t in ('test','worked')])
    E=m.param(m.root+'embed_tokens.weight')
    pref=E[tokens[:,:T]].bfloat16().contiguous()
    y=E[tokens[:,T:T+128]].bfloat16().contiguous()
    names=['BF','Paired','ChanMix16','MixKVQ','AATC','ChanMix8']
    if long:names.remove('ChanMix8')
    if tuned:
        assert long
        names=['BF','MixKVQ2']
    overflow=None
    states={key:y.clone() for key in names};del E,y
    pos,cs=m.position(pref[:1,:,:1].new_zeros(1,T+128,1).cuda())
    pre=tuple(c[:,:T] for c in cs);suf=tuple(c[:,T:] for c in cs)
    mask=causal_lower_right(128,T+128)
    actual=0
    mx=mxinit(m.cfg,T=T)
    depth=m.cfg.num_hidden_layers
    small=(520*depth+15875)//15876
    if tuned:mx2=mxinit(m.cfg,2,14,T)
    for i in range(m.cfg.num_hidden_layers):
        layer=m.layer(i);att=layer.self_attn
        chanunits=cminit(m.cfg,cs0,i,True);other=cminit(m.cfg,cs0,i) if not long and overflow is None else None;units=mod41(m,att,i,tag,bits)
        lk=pack.pairmap(plans['Mass'][i])
        orig=att.forward
        def predict(hidden_states,position_embeddings,**kw):
            q,K,V,_=components(att,hidden_states,position_embeddings)
            kk,vv=hist
            head=F.scaled_dot_product_attention(q.flatten(1,2).bfloat16(),torch.cat([kk,K.bfloat16()],2),torch.cat([vv,V.bfloat16()],2),attn_mask=mask,enable_gqa=True)
            return att.o_proj(head.transpose(1,2).flatten(2)),None
        for j in range(0,len(tokens),bsz):
            sl=slice(j,j+bsz)
            X=pref[sl].cuda();U=layer.input_layernorm(X)
            q,K,V,_=components(att,U,pre)
            pref[sl].copy_(layer(X,position_ids=pos[:,:T],position_embeddings=pre))
            layer.self_attn.forward=predict
            for name,seq in states.items():
                if name=='BF':hist=K.bfloat16(),V.bfloat16()
                if name=='Paired':
                    P=prekeys(att,U);bias=A.shift0(P,att)
                    rec=pack.slow(P,bias,lk,True)
                    assert rec.nbytes==P.numel()*5//16
                    pk=pack.unpack38(rec,bias,lk,True)
                    pv=packed_value(V,H)
                    if j==0:
                        assert torch.equal(pk,A.reconstruct(P,bias,plans['Mass'][i]))
                        assert torch.equal(pv,value(V,'F',H).bfloat16())
                    hist=rotate(pk,pre).bfloat16(),pv
                if name=='ChanMix8':
                    if overflow is not None:continue
                    hist=cmround(other[0],K),cmround(other[1],V)
                    if not all(t.isfinite().all() for t in hist):
                        overflow=(i,j,int((~hist[0].isfinite()).sum()),int((~hist[1].isfinite()).sum()),float(K.abs().max()),float(V.abs().max()))
                        g.log('nonfinite F8',tag,overflow)
                        continue
                if name=='ChanMix16':hist=cmround(chanunits[0],K),cmround(chanunits[1],V)
                if name=='MixKVQ':hist=mxround(mx,q,K,V)
                if name=='MixKVQ2':
                    hist=mxround(mx2,q,K,V,2) if i<depth-small else mxround(mx,q,K,V)
                if name=='AATC':
                    aa,ab,sz=aarogram(units,att,U,pre)
                    if j==0:actual+=sz//bsz
                    hist=aa,ab
                if j==0:assert all(t.isfinite().all() for t in hist),(name,i)
                seq[sl].copy_(layer(seq[sl].cuda(),position_ids=pos[:,T:],position_embeddings=suf))
            layer.self_attn.forward=orig
        del layer,att,orig,units,chanunits
        if i%2==0:g.log('cache',tag,i,torch.cuda.max_memory_allocated()//1048576)
    cap=80*T*m.h*m.cfg.num_hidden_layers
    assert actual<=cap
    size=dict(BF=cap*32//5,Paired=cap,ChanMix16=cap,ChanMix8=cap,MixKVQ=(1024+39920*T//512)*m.h*m.cfg.num_hidden_layers,AATC=actual)
    if tuned:
        size['MixKVQ2']=size['MixKVQ']+(depth-small)*m.h*15876
        assert 0<=cap-size['MixKVQ2']<15876*m.h
    head=m.head();norm=k.weights(m)
    rows=[]
    for j,tok in enumerate(tokens):
        for name,X in states.items():
            if name=='ChanMix8' and overflow is not None:continue
            logits=k.final_logits(X[j].cuda(),m,norm,head)
            losses=F.cross_entropy(logits,tok[T+1:T+129].cuda(),reduction='none')
            assert losses.isfinite().all()
            rows.append(dict(panel='Wiki' if j<n else 'GSM',item=j%n,sha=hashlib.sha256(tok.numpy().tobytes()).hexdigest(),method=name,n=128,loss=losses.double().mean().item(),prefixbytes=size[name],cap=cap,f8status=json.dumps(overflow) if overflow is not None else ('not run' if long else 'finite')))
    f=out/(tag+('_tuned41.csv' if tuned else '_long41.csv' if long else '_matched41.csv'));save(f.with_suffix('.part'),rows);f.with_suffix('.part').replace(f);g.log('done',tag)
if __name__=='__main__':work(*sys.argv[1].split('=',1))
