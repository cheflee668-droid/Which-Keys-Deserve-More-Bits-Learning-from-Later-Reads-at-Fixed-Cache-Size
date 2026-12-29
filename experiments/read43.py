"""Allocation scope and rate sweep. Shared native prefix. No reference logit is used at calibration."""
from score40 import *
from matched41 import packed_value,causal_lower_right
from origin25 import save
import dp43, hashlib,sys,time
from pathlib import Path
folder=Path('measure43')
def encoded(P,bias,b,return_tensor=False):
    # Per channel, store the four metadata bytes followed by eight bytes per plane.
    # Return a reconstructed prefix and the two physical payload lengths.
    y=(P-bias).unflatten(2,(-1,64)).transpose(-1,-2)
    bits=b[None,:,None,:,None,None]
    l,h,c,_=A.cells(y.unflatten(-1,(2,32)),bits)
    codes=c.flatten(-2).byte()
    meta=torch.cat((l,h),-1).flatten(-2).to(torch.float8_e4m3fn).view(torch.uint8)
    l,h,c,_=A.cells(y[:,:,0,:,1:],b[None,:,:,None])
    codes[:,:,0]=F.pad(c.byte(),(1,0))
    word=P[:,:,:1].transpose(2,3).bfloat16().view(torch.int16).int()
    word=torch.cat([word&255,word>>8],-1).byte()
    meta[:,:,0]=torch.cat((torch.cat((l,h),-1).to(torch.float8_e4m3fn).view(torch.uint8),word),-1)
    shift=torch.arange(8,device=P.device,dtype=torch.uint8)
    packets=[];z=torch.zeros_like(codes)
    for plane in range(int(b.max())):
        ii,jj=torch.where(b>plane)
        w=((codes[:,ii,:,jj]>>plane)&1).unflatten(-1,(8,8))
        buf=(w<<shift).sum(-1,dtype=torch.uint8)
        packets.append(buf)
        z[:,ii,:,jj]|=(((buf[...,None]>>shift)&1).flatten(-2)<<plane)
    assert torch.equal(z,codes)
    lo,hi=meta.view(torch.float8_e4m3fn).float().unflatten(-1,(2,2)).unbind(-1)
    lo[:,:,0,:,1]=lo[:,:,0,:,0];hi[:,:,0,:,1]=hi[:,:,0,:,0]
    decoded=lo[...,None]+z.unflatten(-1,(2,32))*((hi-lo)[...,None]/((1<<bits)-1))
    R=(decoded.flatten(-2).transpose(-1,-2).flatten(2,3)+bias).bfloat16()
    R[:,:,0]=meta[:,:,0,:,2:].contiguous().view(torch.bfloat16).squeeze(-1)
    sz=sum(t.nbytes for t in packets)+meta.nbytes
    assert sz==P.shape[0]*(P.shape[2]//64)*(4*b.numel()+8*int(b.sum()))
    assert torch.equal(R,A.reconstruct(P,bias,b))
    return R if return_tensor else sz
def load(tag):
    costs=np.load(folder/(tag+'_curves43.npz'))['costs']
    return {j:torch.as_tensor(y,dtype=torch.int32,device='cuda') for j,y in dp43.plans(costs).items()}
@torch.inference_mode()
def test(tag,path):
    g.settings()
    m=Checkpoint(path);H=k.matrix(m)
    plans=load(tag)
    if tag not in ['q14','q32']:plans['Paired']=A.loadplan(tag)['Mass']
    kind=os.getenv('RANGE43','both')
    E=m.param(m.root+'embed_tokens.weight')
    batches=[]
    for T,n,offset in [(512,64,81920),(8064,10,123000)]:
        if kind!='both' and str(T)!=kind:continue
        dest=folder/f'{tag}_{T}score43.csv'
        if dest.exists():continue
        ids=torch.cat([m.ids(t,T+129,n,offset) for t in ('test','worked')])
        pos,cs=m.position(torch.zeros((1,T+128,1),device="cuda",dtype=torch.bfloat16))
        assert cs[0].dtype==torch.bfloat16 and cs[1].float().abs().mean()>.1
        data=E[ids[:,:T+128]].bfloat16().cpu()
        states={key:data[:,T:].contiguous().clone() for key in ['BF',*plans]}
        batches.append((dest,T,ids,pos,cs,data[:,:T].contiguous(),states))
        del data
    del E
    if not batches:return
    payload={key:0 for key in plans}
    for i in range(m.cfg.num_hidden_layers):
        layer=m.layer(i);att=layer.self_attn;orig=att.forward
        def predict(hidden_states,position_embeddings,**kw):
            q,K,V,_=components(att,hidden_states,position_embeddings)
            y=F.scaled_dot_product_attention(q.flatten(1,2).bfloat16(),torch.cat([kp,K.bfloat16()],2),torch.cat([vp,V.bfloat16()],2),attn_mask=mask,enable_gqa=True)
            return att.o_proj(y.transpose(1,2).flatten(2)),None
        for dest,T,ids,pos,cs,pref,states in batches:
            pre=tuple(c[:,:T] for c in cs);suf=tuple(c[:,T:] for c in cs)
            mask=causal_lower_right(128,T+128)
            batch=4 if T==512 else 1
            for start in range(0,len(ids),batch):
                sl=slice(start,start+batch)
                X=pref[sl].cuda();U=layer.input_layernorm(X)
                _,K,V,_=components(att,U,pre)
                pref[sl].copy_(layer(X,position_ids=pos[:,:T],position_embeddings=pre))
                P=prekeys(att,U);bias=A.shift0(P,att)
                pv=packed_value(V,H)
                att.forward=predict
                for method,y in states.items():
                    if method=='BF':kp,vp=K.bfloat16(),V.bfloat16()
                    else:
                        bits=plans[method][i]
                        if start==0 and T==batches[0][1]:
                            payload[method]+=encoded(P[:1,:,:128],bias,bits)
                        rp=A.reconstruct(P,bias,bits)
                        kp,vp=rotate(rp,pre).bfloat16(),pv
                    y[sl].copy_(layer(y[sl].cuda(),position_ids=pos[:,T:],position_embeddings=suf))
                att.forward=orig
                del X,U,K,V,P,pv,kp,vp,rp
        del layer,att,orig
        if i%4==0:g.log('sweep',tag,i,torch.cuda.max_memory_allocated()/2**20)
    head=m.head();norm=k.weights(m)
    for dest,T,ids,pos,cs,pref,states in batches:
        rows=[]
        for j,seq in enumerate(ids):
            label=seq[T+1:T+129].cuda()
            uid=hashlib.sha256(seq.numpy().tobytes()).hexdigest()
            for name,x in states.items():
                logits=k.final_logits(x[j].cuda(),m,norm,head)
                lp=logits.log_softmax(-1)
                if name=='BF':
                    base=lp;prob=lp.exp()
                ce=F.cross_entropy(logits,label,reduction='none').double().mean().item()
                kl=(prob*(base-lp)).sum(-1).double().mean().item()
                b=2 if name=='Paired' else 16 if name=='BF' else int(name[-1])
                n=D=m.h*m.cfg.num_hidden_layers
                size=n*T*16*(32 if name=='BF' else b+3)
                if name!='BF':assert payload[name]*(T//128)+n*T*40==size,(name,size)
                assert np.isfinite(ce+kl)
                rows.append(dict(panel='Wiki' if j<len(ids)//2 else 'GSM',item=j%(len(ids)//2),sha=uid,method=name,loss=ce,kl=kl,prefixbytes=size,rate=32 if name=='BF' else b+3))
        assert np.mean([r['loss'] for r in rows if r['method']=='BF'])<3
        assert len({r['loss'] for r in rows if r['item']==0 and r['panel']=='Wiki'})>=12
        save(dest,rows);g.log('saved',dest)
    g.log('DONE',tag)
if __name__=='__main__':test(*sys.argv[1].split('=',1))
