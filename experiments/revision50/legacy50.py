"""Audit the original inversion on exactly the original 24 segments."""
from roll50 import *
import math
def native_errors(q,K,v,candidates):
    # Metric at every teacher-forced target. Keep 0:4 and current block exact.
    J=torch.arange(2048,device='cuda')
    values=[]
    for take in J[64:2047].split(128):
        live=J[None,:]<=take[:,None]
        mutable=(J[None,:]<(take[:,None]//64*64))&(J[None,:]>=4)
        Q=q.index_select(-2,take)*(128**-.5)
        base=(Q@K[:,:,None].transpose(-2,-1)).masked_fill(~live,-torch.inf)
        lp=base.log_softmax(-1);p=lp.exp()
        ref=p@v[:,:,None]
        vals=[]
        for kp in candidates:
            eta=(Q@(kp-K)[:,:,None].transpose(-1,-2))*mutable
            kl=torch.logsumexp(lp+eta,-1)-(p*eta).sum(-1)
            pert=(lp+eta).softmax(-1)
            err=(pert@v[:,:,None]-ref).square().sum(-1)
            vals.append(torch.stack([kl,err],-1))
        values.append(torch.stack(vals).flatten(2,3).cpu())
    return torch.cat(values,-2)

@torch.inference_mode()
def audit(tag,path):
    g.settings();m=Checkpoint(path);H=k.matrix(m)
    means=torch.load(g.D/f'{tag}_const25.pt',weights_only=True,map_location='cpu')[:,1].float().cuda()
    data=k.select(m,'text')
    ids=torch.cat([a for a,b in data])
    assert ids.shape==(24,2048)
    names=['BF','Gain','Clip','GainV','ClipV']
    E=m.param(m.root+'embed_tokens.weight')
    states={name:E[ids].bfloat16().cpu() for name in names}
    del E
    pos,cs=m.position(states['BF'][:1].cuda())
    pre=tuple(c[:,:1984] for c in cs)
    mask=k.mask8(2048,'cuda')
    measurements=[]
    for i in range(m.cfg.num_hidden_layers):
        l=m.layer(i);att=l.self_attn;orig=att.forward
        def forward(hidden_states,position_embeddings,**kw):
            q,K,V,_=components(att,hidden_states,position_embeddings)
            P=prekeys(att,hidden_states)
            full,clip=grids(P,att,means[i])
            if name=='BF':
                obs=native_errors(q,K,V,[rotate(t.bfloat16(),cs).float() for t in (full,clip)])
                a=obs.mean((2,3));b=obs[:,:,:,31::32].mean((2,3))
                c=obs.mean(3)
                for side,grid in enumerate(('Gain','Clip')):
                    for jb in range(2):
                        measurements.append(dict(layer=i,item=start+jb,method=grid,kl=float(a[side,jb,0]),
                            value=float(a[side,jb,1]),sampled=float(b[side,jb,0]),
                            heads=' '.join(str(float(z)) for z in c[side,jb,:,0])))
                return orig(hidden_states=hidden_states,position_embeddings=position_embeddings,**kw)
            rec=(clip if name.startswith('Clip') else full)[:,:,:1984]
            key=rotate(rec.bfloat16(),pre).bfloat16()
            val=V[:,:,:1984].bfloat16() if name.endswith('V') else next(g.apply(V[:,:,:1984],'r',H,[9])).bfloat16()
            key[:,:,:4]=K[:,:,:4]
            val[:,:,:4]=V[:,:,:4]
            ans=F.scaled_dot_product_attention(q.flatten(1,2).bfloat16(),torch.cat((key,K.bfloat16()),2),torch.cat((val,V.bfloat16()),2),attn_mask=mask,enable_gqa=True)
            return att.o_proj(ans.transpose(1,2).flatten(2)),None
        att.forward=forward
        for name,state in states.items():
            for start in range(0,24,2):
                s=state[start:start+2]
                s.copy_(l(s.cuda(),position_ids=pos,position_embeddings=cs))
        att.forward=orig
        del att,l,orig
        if i%4==0:g.log('audit',i)
    store50(target/f'{tag}_auditlayers50.csv',measurements)
    head=m.head();norm=k.weights(m)
    rows=[]
    for j,t in enumerate(ids):
        out={a:[0.,0.,0.] for a in names}
        for start in range(64,2047,256):
            stop=min(start+256,2047)
            y=t[start+1:stop+1].cuda()
            for name in names:
                logits=k.final_logits(states[name][j,start:stop].cuda(),m,norm,head)
                lp=logits.log_softmax(-1)
                if name=='BF':ref=lp;p=ref.exp()
                nll=F.nll_loss(lp,y,reduction='none')
                out[name][0]+=float(nll.double().sum())
                out[name][1]+=float((p*(ref-lp)).sum(-1).double().sum())
                out[name][2]+=float(nll[31::32].double().sum())
                del lp,logits
        for name,(loss,kl,sampled) in out.items():
            rows.append(dict(item=j,method=name,loss=loss/1983,kl=kl/1983,sampled=sampled/61))
    store50(target/f'{tag}_audit50.csv',rows)
    g.log('DONE',tag)
if __name__=='__main__':audit(*sys.argv[1].split('=',1))
