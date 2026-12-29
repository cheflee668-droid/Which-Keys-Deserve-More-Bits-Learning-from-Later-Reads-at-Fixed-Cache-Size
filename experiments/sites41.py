"""Position-level decomposition of joint attention KL at native reader states."""
from focus41 import *
@torch.inference_mode()
def probe(tag,path):
    g.settings();m=Checkpoint(path);prepare40(tag)
    N=24
    samples={'Wiki':m.ids('test',512,N,0),'Exam':torch.cat([x for x,y in held(m,tag,'text')])[:N],
             'Math':torch.cat([x for x,y in math32.mathdata(m,tag,'text')])[:N],
             'Stories':torch.cat([x for x,y in stories41(m,tag,'text')])[:N]}
    E=m.param(m.root+'embed_tokens.weight')
    batches=[(name,2*j,E[x].bfloat16()) for name,tokens in samples.items() for j,x in enumerate(tokens.split(2))]
    pos,cs=m.position(batches[0][2][:1].cuda());del E
    R=torch.arange(95,512,64,device='cuda');I=torch.arange(512,device='cuda')
    vis=I[None,:]<=R[:,None];seal=I[None,:]<(R[:,None]//64*64)
    def avg(x):return x.mean((1,2,3))
    rows=[]
    for i in range(m.cfg.num_hidden_layers):
        l=m.layer(i);att=l.self_attn
        for name,j,x in batches:
            X=x.cuda();u=l.input_layernorm(X)
            q,K,_,_=components(att,u,cs)
            P=prekeys(att,u);shift=A.shift0(P,att)
            Q=(q.index_select(-2,R)*128**-.5).double()
            logits=(Q@K.double()[:,:,None].transpose(-1,-2)).masked_fill(~vis,-torch.inf)
            lp=logits.log_softmax(-1);p=lp.exp()
            def calc(mode):
                rec=A.reconstruct(P,shift,A.layouts[mode][i])
                e=Q@(rotate(rec,cs).float()-K).double()[:,:,None].transpose(-1,-2)
                e=e*seal
                y=e-torch.logsumexp(lp+e,-1,keepdim=True)
                return p*(y.expm1()-y),e
            flat,ef=calc('Flat');paired,ep=calc('Mass')
            d=flat-paired
            peak=logits.masked_fill(~seal,-torch.inf).argmax(-1,True)
            alt=logits.masked_fill(~(seal&(I>0)),-torch.inf).argmax(-1,True)
            def top(z,r):return z.gather(-1,r).squeeze(-1)
            # Probability-weighted and uniformly averaged squared changes on the same sealed support.
            w=p*seal;M=w.sum(-1)
            D=(ef.square()-ep.square())/2
            U=(D.sum(-1)/seal.sum(-1))*M
            weighted=(w*D).sum(-1)
            meanpart=.5*((p*ef).sum(-1).square()-(p*ep).sum(-1).square())
            stats=dict(flat=flat.sum(-1),paired=paired.sum(-1),first=d[...,0],early=d[...,1:4].sum(-1),
                       later=(d*(seal&(I>=4))).sum(-1),live=(d*(~seal)).sum(-1),
                       mass_first=p[...,0],sealed=M,top_mass=top(p,peak),peak=top(d,peak),
                       nonfirst=top(d,alt),nonfirst_mass=top(p,alt),share_first=(peak.squeeze(-1)==0).double(),
                       uniform=U,alignment=weighted-U,centering=-meanpart,higher=d.sum(-1)-weighted+meanpart)
            ar=torch.stack([avg(y) for y in stats.values()],1).cpu().numpy()
            assert np.isfinite(ar).all()
            for t,w0 in enumerate(ar):
                rows.append(dict(panel=name,layer=i,item=j+t,**dict(zip(stats,w0))))
            x.copy_(l(X,position_ids=pos,position_embeddings=cs))
        del att,l
        if i%4==0:g.log('sites',tag,i,torch.cuda.max_memory_allocated()//1048576)
    f=g.D/'measure41'/(tag+'_sites41.csv')
    save(f.with_suffix('.part'),rows);f.with_suffix('.part').replace(f);g.log('done',tag)
if __name__=='__main__':probe(*sys.argv[1].split('=',1))
