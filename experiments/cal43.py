"""Score every candidate with common anchors on the same 8192 calibration tokens."""
from score40 import *
from origin25 import save
import hashlib,sys
from pathlib import Path
def curves(P,u,K,cs,shift):
    B,H,N,D=P.shape
    sel=torch.arange(N,device=P.device)
    rr=sel[(sel%64==31)&(sel%512>=64)]
    U=(u.index_select(3,rr)*128**-.5)
    logits=U@K.unsqueeze(2).transpose(-1,-2)
    visible=sel[None,:]<=rr[:,None]
    sealed=sel[None,:]<(rr[:,None]//64)*64
    prob=logits.masked_fill(~visible,-float('inf')).softmax(-1)*sealed
    flat=prob.sum(-1,True)/sealed.sum(-1,True)*sealed
    a,b=U.chunk(2,-1)
    W=torch.cat((b,-a),-1)
    cos,sin=(t[:,None].float() for t in cs)
    def importance(p):
        pp=p.flatten(2,3).transpose(-1,-2)
        def mul(x):return pp@x.flatten(2,3)
        return (.5*mul(U.square())*cos.square()+.5*mul(W.square())*sin.square()+mul(U*W)*sin*cos).clamp_min(0)
    score=importance(prob);uniform=importance(flat)
    out=[]
    for j in range(1,6):
        bits=torch.full((H,D),j,device=P.device,dtype=torch.int32)
        err=A.reconstruct(P,shift,bits).float()-P
        err2=err.square()
        out.append(torch.stack([err2.sum((0,2)),(score*err2).sum((0,2)),(uniform*err2).sum((0,2))]))
    return torch.stack(out,-1).double().cpu().numpy()
@torch.inference_mode()
def fit(tag,path):
    g.settings();m=Checkpoint(path)
    assert m.d==128
    E=m.param(m.root+'embed_tokens.weight')
    tokens=m.ids('validation',512,16,0)
    states=[E[tokens].bfloat16().cpu(),E[tokens.reshape(1,8192)].bfloat16().cpu()]
    del E
    pairs=[m.position(x[:1].cuda()) for x in states]
    acc=[]
    for i in range(m.cfg.num_hidden_layers):
        l=m.layer(i)
        att=l.self_attn
        layer=[]
        for ix,(st,(pos,cs)) in enumerate(zip(states,pairs)):
            groups=[]
            for x in st.split(2):
                X=x.cuda()
                z=l.input_layernorm(X)
                q,K,_,_=components(att,z,cs)
                P=prekeys(att,z)
                c=curves(P,q,K,cs,A.shift0(P,att))
                if i==0 and ix==0 and not groups:
                    exact=A.scores(P,q,K,cs,A.shift0(P,att))['Weighted'].cpu().numpy()/2
                    diff=np.max(np.abs(exact-c[1,:,:,:3]))/max(1.e-12,np.max(exact))
                    assert diff<.0005,diff
                    g.log('direct-check',diff)
                groups.append(c)
                del q,K,z,P
                x.copy_(l(X,position_ids=pos,position_embeddings=cs))
                del X
            layer.append(sum(groups))
        del l,att
        acc.append(np.array(layer))
        if i%4==0:g.log('costs',tag,i,torch.cuda.max_memory_allocated()/2**20)
    costs=np.stack(acc,axis=2)
    assert np.isfinite(costs).all()
    dst=Path('measure43')/(tag+'_curves43.npz')
    with dst.with_suffix('.part').open('wb') as f:np.savez_compressed(f,costs=costs,sha=hashlib.sha256(tokens.numpy().tobytes()).hexdigest(),check=diff)
    dst.with_suffix('.part').replace(dst)
    g.log('DONE',tag,costs.shape)
if __name__=='__main__':fit(*sys.argv[1].split('=',1))
