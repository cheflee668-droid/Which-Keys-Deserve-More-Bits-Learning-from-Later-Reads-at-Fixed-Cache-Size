"""Paired prefix intervention. No changes to the history of any continuation."""
from control49 import *
import time

@torch.inference_mode()
def test(tag,path):
    # When scheduled concurrently, wait for the atomic calibration output.
    for _ in range(450):
        if (root49/f'{tag}_layout49.csv').is_file():break
        time.sleep(2)
    else:raise RuntimeError("Calibration output missing")
    g.settings();m=Checkpoint(path);H=k.matrix(m)
    plans=layouts(tag)
    fixed=torch.full((m.h,128),2,device="cuda",dtype=torch.int32)
    E=m.param(m.root+'embed_tokens.weight')
    batches=[]
    for T,n,offset in [(512,64,81920),(8064,10,123000)]:
        if os.getenv("T49","both") not in ("both",str(T)):continue
        raw=torch.cat([m.ids(t,T+129,n,offset) for t in ('test','worked')])
        for bos in [0,1]:
            dest=root49/f'{tag}_{T}_{bos}suffix49.csv'
            if dest.exists():continue
            ids=native(m,raw,bos)
            cases=[('BF',-1,0,0)]
            for exact in [1,4]:
                cases.append(('First',-1,0,exact))
                for method in ['Raw','Mass','Flat']:
                    cases.append((method,bos,exact,exact))
                    if method!='Raw' and T==512:
                        cases.append((method,1-bos,exact,exact))
                    if method!='Raw' and exact==4:
                        cases.append((method,bos,1,4))
            pos,cs=m.position(torch.zeros((1,T+128,1),device="cuda",dtype=torch.bfloat16))
            assert cs[0].dtype==torch.bfloat16 and cs[1].float().abs().mean()>.1
            data=E[ids[:,:T+128]].bfloat16().cpu()
            states={key:data[:,T:].contiguous().clone() for key in cases}
            batches.append((dest,T,bos,ids,pos,cs,data[:,:T].contiguous(),states))
            del data
    del E
    if not batches:return
    for i in range(m.cfg.num_hidden_layers):
        layer=m.layer(i);att=layer.self_attn;orig=att.forward
        def predict(hidden_states,position_embeddings,**kw):
            q,K,V,_=components(att,hidden_states,position_embeddings)
            y=F.scaled_dot_product_attention(q.flatten(1,2).bfloat16(),torch.cat([kp,K.bfloat16()],2),torch.cat([vp,V.bfloat16()],2),attn_mask=mask,enable_gqa=True)
            return att.o_proj(y.transpose(1,2).flatten(2)),None
        for dest,T,bos,ids,pos,cs,pref,states in batches:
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
                for (method,train,fitkeep,keep),y in states.items():
                    if method=='BF':kp,vp=K.bfloat16(),V.bfloat16()
                    else:
                        bits=fixed if method=='First' else plans[train,fitkeep,method][i]
                        rp=A.reconstruct(P,bias,bits)
                        if keep==4:rp[:,:,1:4]=P[:,:,1:4].bfloat16()
                        kp,vp=rotate(rp,pre).bfloat16(),pv
                        if not start:
                            assert torch.equal(kp[:,:,:keep],K[:,:,:keep].bfloat16())
                    y[sl].copy_(layer(y[sl].cuda(),position_ids=pos[:,T:],position_embeddings=suf))
                att.forward=orig
                del X,U,K,V,P,pv,kp,vp,rp
        del layer,att,orig
        if i%2==0:g.log('suffix',tag,i,torch.cuda.max_memory_allocated()/2**20)
    head=m.head();norm=k.weights(m)
    for dest,T,bos,ids,pos,cs,pref,states in batches:
        rows=[]
        for j,seq in enumerate(ids):
            label=seq[T+1:T+129].cuda()
            uid=hashlib.sha256(seq.numpy().tobytes()).hexdigest()
            yid=hashlib.sha256(seq[1:].numpy().tobytes()).hexdigest()
            for (method,train,fitkeep,keep),x in states.items():
                logits=k.final_logits(x[j].cuda(),m,norm,head)
                lp=logits.log_softmax(-1)
                if method=='BF':
                    base=lp;prob=lp.exp();top=lp.argmax(-1)
                ce=F.cross_entropy(logits,label,reduction='none').double().mean().item()
                kl=(prob*(base-lp)).sum(-1).double().mean().item()
                correct=(lp.argmax(-1)==label).sum().item()
                flips=(lp.argmax(-1)!=top).sum().item()
                size=m.h*m.cfg.num_hidden_layers*(T*(512 if not keep else 80)+max(keep-1,0)*256)
                assert np.isfinite(ce+kl)
                rows.append(dict(panel='Wiki' if j<len(ids)//2 else 'GSM',item=j%(len(ids)//2),T=T,bos=bos,sha=uid,rest=yid,method=method,train=train,fitkeep=fitkeep,keep=keep,loss=ce,kl=kl,correct=correct,flips=flips,prefixbytes=size))
        assert np.mean([r['loss'] for r in rows if r['method']=='BF'])<3
        save(dest.with_suffix('.part'),rows);dest.with_suffix('.part').replace(dest);g.log('saved',dest)
    g.log('DONE',tag)
if __name__=='__main__':test(*sys.argv[1].split('=',1))
