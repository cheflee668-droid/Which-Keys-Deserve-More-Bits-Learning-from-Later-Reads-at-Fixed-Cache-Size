"""Refit per-head maps under native BOS and exact prefix interventions."""
from score40 import *
import hashlib, sys
from pathlib import Path
from origin25 import save
from matched41 import packed_value, causal_lower_right
root49=Path("measure49")
root49.mkdir(exist_ok=True)
def native(m, ids, bos):
    out=ids.clone()
    if bos:
        index=m.cfg.bos_token_id
        assert index in (1,128000) and not (ids==index).any()
        out[:,0]=index
        assert torch.equal(ids[:,1:],out[:,1:])
    return out
def costs(P,q,K,cs,bias):
    B,H,N,D=P.shape
    err=[]
    for width in (1,2,3):
        plan=torch.full((H,D),width,device=P.device,dtype=torch.int32)
        err.append(A.reconstruct(P,bias,plan).float()-P)
    out={}
    for k0 in [1,4]:
        out[k0,'Raw']=torch.stack([e[:,:,k0:].square().sum((0,2)) for e in err],-1)
        for rule in ('Flat','Mass'):
            out[k0,rule]=torch.zeros(H,D,3,dtype=torch.float64,device=P.device)
    imp=[]
    for r in range(95,N,64):
        n=r//64*64
        u=q[:,:,:,r,:]*(128**-.5)
        att=u@K[:,:,:n].transpose(-1,-2)
        mass=torch.logsumexp(att,-1)-torch.logsumexp(u@K[:,:,:r+1].transpose(-1,-2),-1)
        pd=(att.softmax(-1)*mass.exp().unsqueeze(-1)).unsqueeze(-1).double()
        a,b=u.chunk(2,-1)
        h=u.unsqueeze(-2)*cs[0][:,None,None,:n].float()+torch.cat((b,-a),-1).unsqueeze(-2)*cs[1][:,None,None,:n].float()
        imp.append(torch.stack([pd[:,:,:,:,0].sum(-1),pd[:,:,:,0,0],pd[:,:,:,1:4,0].sum(-1),pd[:,:,:,4:64,0].sum(-1)],-1).mean((0,1,2)))
        for j,e in enumerate(err):
            z=(h*e[:,:,None,:n]).double()
            loss=z.expm1()-z
            for rule,wgt in [('Flat',pd.mean(3,True)),('Mass',pd)]:
                weighted=wgt*loss
                out[1,rule][...,j]+=weighted.sum((0,2,3))
                out[4,rule][...,j]+=weighted[:,:,:,4:].sum((0,2,3))
    return out,torch.stack(imp).mean(0)
@torch.inference_mode()
def fit(tag,path):
    g.settings()
    m=Checkpoint(path)
    old={**A.loadplan(tag),**load40(tag)}
    ids=m.ids('validation',512,8,0)
    E=m.param(m.root+'embed_tokens.weight')
    xs=[E[native(m,ids,b)].bfloat16().cpu() for b in [0,1]]
    del E
    pos,cs=m.position(xs[0][:1].cuda())
    rows=[];profile=[]
    for i in range(m.cfg.num_hidden_layers):
        l=m.layer(i);att=l.self_attn
        for bos,s in enumerate(xs):
            lst=[];probes=[]
            for x in s.split(2):
                X=x.cuda();u=l.input_layernorm(X)
                q,K,_,_=components(att,u,cs)
                P=prekeys(att,u)
                c,pr=costs(P,q,K,cs,A.shift0(P,att))
                lst.append(c);probes.append(pr)
                x.copy_(l(X,position_ids=pos,position_embeddings=cs))
            mass,p0,p13,p463=torch.stack(probes).mean(0).tolist()
            for k0 in [1,4]:
                arr={rule:sum(d[k0,rule] for d in lst).double().cpu().numpy() for rule in ('Mass','Flat','Raw')}
                plans={rule:A.allocate(cost) for rule,cost in arr.items()}
                for rule,y in plans.items():
                    if not bos and k0==1 and rule!='Raw':
                        assert np.array_equal(old[rule][i].cpu().numpy(),y),(tag,i,rule)
                    for h,row in enumerate(y):
                        rows.append(dict(layer=i,head=h,bos=bos,keep=k0,rule=rule,bits='w'+''.join(map(str,row))))
                def price(y):
                    return np.take_along_axis(arr['Mass'],(y-1)[...,None],-1).sum()
                profile.append(dict(layer=i,bos=bos,keep=k0,mass=mass,p0=p0,p13=p13,p463=p463,
                      price=price(plans['Flat'])-price(plans['Mass']),changed=(plans['Flat']!=plans['Mass']).sum()))
        if i%4==0:g.log('cal49',tag,i,m.cfg.bos_token_id,torch.cuda.max_memory_allocated()/2**20)
        del l,att
    for kind,data in [('profile',profile),('layout',rows)]:
        f=root49/f'{tag}_{kind}49.part'
        save(f,data);f.replace(f.with_suffix('.csv'))
    g.log('DONE',tag)
def layouts(tag):
    rows=read(root49/f'{tag}_layout49.csv')
    out={}
    for b in [0,1]:
        for k0 in [1,4]:
            for rule in ('Mass','Flat','Raw'):
                tab=[list(map(int,r['bits'][1:])) for r in rows if int(r['bos'])==b and int(r['keep'])==k0 and r['rule']==rule]
                out[b,k0,rule]=torch.tensor(tab,dtype=torch.int32,device='cuda').view(32,8,128)
                assert (out[b,k0,rule].sum(-1)==256).all()
    return out
if __name__=='__main__':fit(*sys.argv[1].split('=',1))
