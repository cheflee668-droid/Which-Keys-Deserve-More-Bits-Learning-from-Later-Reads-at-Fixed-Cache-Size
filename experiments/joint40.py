"""Whole-head KL on native held-out reads with every channel perturbed together."""
from score40 import *
@torch.inference_mode()
def run(tag,path):
    g.settings();m=Checkpoint(path)
    prepare40(tag)
    ids=m.ids("test",512,24,0)
    E=m.param(m.root+"embed_tokens.weight")
    batches=[E[x].bfloat16() for x in ids.split(2)]
    del E
    pos,cs=m.position(batches[0][:1].cuda())
    rows=[]
    R=torch.arange(95,512,64,device="cuda")
    I=torch.arange(512,device="cuda")
    vis=I[None,:]<=R[:,None]
    seal=I[None,:]<(R[:,None]//64*64)
    for i in range(m.cfg.num_hidden_layers):
        l=m.layer(i);att=l.self_attn
        for j,x in enumerate(batches):
            X=x.cuda();u=l.input_layernorm(X)
            q,K,_,_=components(att,u,cs)
            P=prekeys(att,u);bias=shift0(P,att)
            Q=(q.index_select(-2,R)*128**-.5).double()
            native=(Q@K.double()[:,:,None].transpose(-1,-2)).masked_fill(~vis,-torch.inf)
            lp=native.log_softmax(-1);p=lp.exp()
            def kl(e):return torch.logsumexp(lp+e,-1)-(p*e).sum(-1)
            def avg(y):return y.mean((1,2,3))
            stats=[]
            for name in ("Mass","Weighted","Fisher","Exact","Flat","Shift","Energy","Raw"):
                rec=A.reconstruct(P,bias,A.layouts[name][i])
                # Include final rotary rounding only in the deployed version.
                joint=rotate(rec,cs).float()-K
                linear=rotate(rec.float()-P,cs)
                e=(Q@linear.double()[:,:,None].transpose(-1,-2))*seal
                actual=(Q@joint.double()[:,:,None].transpose(-1,-2))*seal
                second=(p*e.square()).sum(-1)*.5
                centered=second-.5*(p*e).sum(-1).square()
                stats.append(torch.stack([avg(y) for y in (kl(actual),kl(e),centered,second)],-1))
            values=torch.stack(stats).cpu().numpy()
            assert np.isfinite(values).all() and values.min()>-1e-9
            for name,block in zip(("Mass","Weighted","Fisher","Exact","Flat","Shift","Energy","Raw"),values):
                for a0,(jointkl,linkl,fisher,quad) in enumerate(block):
                    rows.append(dict(item=2*j+a0,layer=i,method=name,joint=jointkl,linear=linkl,fisher=fisher,quad=quad))
            x.copy_(l(X,position_ids=pos,position_embeddings=cs))
        del att,l
        if i%5==0:g.log("joint",tag,i)
    out=g.D/"measure40"/f"{tag}_joint40.csv"
    save(out.with_suffix(".part"),rows);out.with_suffix(".part").replace(out)
if __name__=="__main__":run(*sys.argv[1].split("=",1))
