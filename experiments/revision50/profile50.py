"""Standalone streamed Paired calibration, checked against the joint solve."""
from cal50 import *
import time
def mass(P,q,K,cs,shift):
    B,H,N,D=P.shape
    err=[A.reconstruct(P,shift,torch.full((H,D),b,device=P.device,dtype=torch.int32)).float()-P for b in [1,2,3]]
    env=torch.zeros((H,D,3),dtype=torch.double,device=P.device)
    for r in range(95,N,64):
        n=r//64*64
        u=q[:,:,:,r,:]*(128**-.5)
        att=u@K[:,:,:n].transpose(-1,-2)
        lp=torch.logsumexp(att,-1)-torch.logsumexp(u@K[:,:,:r+1].transpose(-1,-2),-1)
        prob=(att.softmax(-1)*lp.exp().unsqueeze(-1)).unsqueeze(-1)
        a,b=u.chunk(2,-1)
        h=u.unsqueeze(-2)*cs[0][:,None,None,:n].float()+torch.cat((b,-a),-1).unsqueeze(-2)*cs[1][:,None,None,:n].float()
        for j,x in enumerate(err):
            f=(h*x[:,:,None,:n]).double()
            env[...,j]+=(prob*(f.expm1()-f)).sum((0,2,3))
    return env.cpu().numpy()

@torch.inference_mode()
def profile(tag,path):
    g.settings()
    m=Checkpoint(path);header=prefix(m,tag)
    plan=np.load(target/(tag+'_plan50.npz'))
    ids=wrap(m.ids('validation',512,8,0),header)
    rows=[]
    for run in range(3):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        E=m.param(m.root+'embed_tokens.weight')
        X=E[ids].bfloat16().cpu()
        del E
        pos,cs=m.position(X[:1].cuda())
        total=0.;scores=[]
        for i in range(m.cfg.num_hidden_layers):
            layer=m.layer(i);att=layer.self_attn
            costs=[]
            for x in X.split(2):
                h=x.cuda();v=layer.input_layernorm(h)
                q,K,_,_=components(att,v,cs)
                P=prekeys(att,v)
                torch.cuda.synchronize()
                mid=time.perf_counter()
                costs.append(mass(P,q,K,cs,A.shift0(P,att)))
                torch.cuda.synchronize()
                total+=time.perf_counter()-mid
                x.copy_(layer(h,position_ids=pos,position_embeddings=cs))
            scores.append(sum(costs))
            del layer,att
        torch.cuda.synchronize()
        mid=time.perf_counter()
        chosen=np.stack([A.allocate(z) for z in scores])
        end=time.perf_counter()
        changes=int((chosen!=plan['Paired']).sum())
        rows.append(dict(run=run,seconds=end-start,score=total,solver=end-mid,peak_MiB=torch.cuda.max_memory_allocated()/2**20,changes=changes))
        g.log(tag,rows[-1])
    store50(target/(tag+'_profile50.csv'),rows)
    g.log('DONE',tag)
if __name__=='__main__':profile(*sys.argv[1].split('=',1))
