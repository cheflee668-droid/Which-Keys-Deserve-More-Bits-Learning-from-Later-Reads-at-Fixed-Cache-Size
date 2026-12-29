"""Matched calibration. Native attention remains normalized over the full causal prefix."""
from held38 import *
import plan38 as A,json
def scores(P,q,K,cs,shift):
    B,H,N,D=P.shape
    # Residuals in the pre-rotary basis, with the same first-position rule.
    err=[reconstruct(P,shift,torch.full((H,D),b,device=P.device,dtype=torch.int32)).float()-P for b in [1,2,3]]
    A=torch.stack([x.square().mean((0,2)) for x in err],-1)
    proj=torch.zeros_like(A);local=torch.zeros_like(A);envelope=torch.zeros_like(A,dtype=torch.double)
    fisher,exact,flat,shifted=[torch.zeros_like(envelope) for _ in range(4)]
    for r in range(95,N,64):
        n=r//64*64
        u=q[:,:,:,r,:]*(128**-.5)
        att=(u@K[:,:,:n].transpose(-1,-2))
        mass=torch.logsumexp(att,-1)-torch.logsumexp(u@K[:,:,:r+1].transpose(-1,-2),-1)
        prob=(att.softmax(-1)*mass.exp().unsqueeze(-1)).unsqueeze(-1)
        pd=prob.double()
        a,b=u.chunk(2,-1)
        h=u.unsqueeze(-2)*cs[0][:,None,None,:n].float()+torch.cat((b,-a),-1).unsqueeze(-2)*cs[1][:,None,None,:n].float()
        for j,x in enumerate(err):
            z=h*x[:,:,None,:n]
            proj[...,j]+=z.square().mean((0,2,3))
            local[...,j]+=(prob*z.square()).sum((0,2,3))
            f=z.double()
            mu=(pd*f).sum(3)
            sec=(pd*f.square()).sum(3)
            fisher[...,j]+=(.5*(sec-mu.square())).sum((0,2))
            v=f.expm1()
            exact[...,j]+=(torch.log1p((pd*v).sum(3))-mu).sum((0,2))
            flat[...,j]+=(pd.mean(3,True)*(v-f)).sum((0,2,3))
            shifted[...,j]+=(pd.roll(13,3)*(v-f)).sum((0,2,3))
            envelope[...,j]+=(prob*(f.expm1()-f)).sum((0,2,3))
    return dict(Raw=A,Energy=proj,Weighted=local,Mass=envelope,Fisher=fisher,Exact=exact,Flat=flat,Shift=shifted)
new=['Fisher','Exact','Flat','Shift']
names=['Weighted','Mass']+new
@torch.inference_mode()
def calibrate(tag,path):
    g.settings();m=Checkpoint(path)
    ids=m.ids('validation',512,8,0)
    E=m.param(m.root+'embed_tokens.weight')
    batches=[E[x].bfloat16() for x in ids.split(2)]
    pos,cs=m.position(batches[0][:1].cuda())
    rows=[];old=A.loadplan(tag)
    for i in range(m.cfg.num_hidden_layers):
        l=m.layer(i);att=l.self_attn
        for j,x in enumerate(batches):
            X=x.cuda();u=l.input_layernorm(X)
            q,K,_,_=components(att,u,cs)
            P=prekeys(att,u)
            costs=scores(P,q,K,cs,shift0(P,att))
            if j==0:total=costs
            else:
                for key in names:total[key]+=costs[key]
            x.copy_(l(X,position_ids=pos,position_embeddings=cs))
        for k0 in names:
            cc=total[k0].double().cpu().numpy()
            assert np.isfinite(cc).all()
            plan=allocate(cc)
            if k0 in old:
                assert np.array_equal(plan,old[k0][i].cpu().numpy()),(tag,i,k0)
                continue
            for h in range(m.h):
                rows.append(dict(layer=i,head=h,rule=k0,bits='w'+''.join(map(str,plan[h])),cost=json.dumps(cc[h].tolist(),separators=(',',':'))))
        del att,l
        if i%5==0:g.log('cal',tag,i,torch.cuda.max_memory_allocated()//1048576)
    save(g.D/'measure40'/f'{tag}_cost40.part',rows)
    (g.D/'measure40'/f'{tag}_cost40.part').replace(g.D/'measure40'/f'{tag}_cost40.csv')
    g.log('DONE fit',tag)

def load40(tag):
    rows=read(g.D/'measure40'/f'{tag}_cost40.csv')
    D=1+max(int(r['layer']) for r in rows)
    return {k:torch.tensor([[int(b) for b in x['bits'][1:]] for x in rows if x['rule']==k],device='cuda',dtype=torch.int32).view(D,-1,128) for k in new}
def prepare40(tag):
    A.prepare(tag)
    A.layouts.update(load40(tag))
    A.schemes.update({r:(r,'First') for r in new})
if __name__=='__main__':
    tag,path=sys.argv[1].split('=',1)
    study=sys.argv[2]
    if study=='fit':calibrate(tag,path)
    else:
        assert study in ('exam','math')
        prepare40(tag)
        run38(tag,path,held if study=='exam' else math32.mathdata,new,study+'40')
        fn=f'{tag}_{study}40.csv'
        (g.D/'measure38'/fn).replace(g.D/'measure40'/fn)
