"""Measure fixed-map KL after setting entire sets of key residuals to zero."""
from control49 import *
@torch.inference_mode()
def probe(tag,path):
    g.settings();m=Checkpoint(path);maps=layouts(tag)
    E=m.param(m.root+'embed_tokens.weight');tokens=m.ids('test',512,24,0)
    batches=[(b,2*j,E[x].bfloat16()) for b in (0,1) for j,x in enumerate(native(m,tokens,b).split(2))]
    pos,cs=m.position(batches[0][2][:1].cuda());del E
    R=torch.arange(95,512,64,device='cuda');I=torch.arange(512,device='cuda')
    vis=I[None,:]<=R[:,None];seal=I[None,:]<(R[:,None]//64*64)
    rows=[]
    for i in range(m.cfg.num_hidden_layers):
        l=m.layer(i);att=l.self_attn
        for b,j,x in batches:
            X=x.cuda();u=l.input_layernorm(X)
            q,K,_,_=components(att,u,cs);P=prekeys(att,u);shift=A.shift0(P,att)
            Q=(q.index_select(-2,R)*128**-.5).double()
            logits=(Q@K.double()[:,:,None].transpose(-1,-2)).masked_fill(~vis,-torch.inf)
            lp=logits.log_softmax(-1);p=lp.exp()
            def err(rule,fit):
                rec=A.reconstruct(P,shift,maps[b,fit,rule][i])
                e=Q@(rotate(rec,cs).float()-K).double()[:,:,None].transpose(-1,-2)
                assert e[...,0].abs().max()==0
                return e*seal
            def kl(e):
                return torch.logsumexp(lp+e,-1)-(p*e).sum(-1)
            ef,ep=err('Flat',1),err('Mass',1)
            def diff(mask):return kl(ef*mask)-kl(ep*mask)
            stats=dict(native=kl(ef)-kl(ep),restore4=diff(I>=4),restore64=diff(I>=64),
                       refit4=kl(err('Flat',4)*(I>=4))-kl(err('Mass',4)*(I>=4)),
                       p0=p[...,0],p13=p[...,1:4].sum(-1),p463=p[...,4:64].sum(-1),sealed=(p*seal).sum(-1))
            result=torch.stack([t.mean((1,2,3)) for t in stats.values()],-1).tolist()
            for r,u1 in enumerate(result):rows.append(dict(bos=b,layer=i,item=j+r,**dict(zip(stats,u1))))
            x.copy_(l(X,position_ids=pos,position_embeddings=cs))
        del l,att
        if i%4==0:g.log('probe',tag,i)
    dest=root49/f'{tag}_attnpaired49.csv'
    save(dest.with_suffix('.part'),rows);dest.with_suffix('.part').replace(dest)
    g.log('DONE',tag)
if __name__=='__main__':probe(*sys.argv[1].split('=',1))
