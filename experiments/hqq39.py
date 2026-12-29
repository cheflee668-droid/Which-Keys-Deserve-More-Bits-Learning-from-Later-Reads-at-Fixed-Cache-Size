"""HQQ proximal optimization on KIVI axes. Each batch item and closed block stops independently."""
import torch,hashlib
from pathlib import Path
assert hashlib.sha256((Path(__file__).resolve().parent/'public39/hqq_optimize.py').read_bytes()).hexdigest()=='c3cadc3332d0c0ae172f347cb244ccc126ebae861160ad0dcab8e76dd4915a64'
from public39.hqq_optimize import optimize_weights_proximal_legacy_step as step,optimize_weights_proximal as opt
def encode(x,key,check=False):
    B,H,T,D=x.shape
    blocked=x.unflatten(2,(-1,64)).transpose(1,2)
    u=blocked.transpose(-1,-2) if key else blocked
    z=u.reshape(-1,H*D,64).float()
    lo,hi=z.aminmax(dim=-1,keepdim=True)
    s=torch.where(hi-lo<=1e-4,1.,3/(hi-lo)).clamp(max=2e4)
    w=z.half();a=(-lo*s).half();s=s.half()
    if check:
        ref=[opt(t,s[i],a[i],[0,3],axis=1) for i,t in enumerate(z)]
    running=torch.ones(len(w),1,1,dtype=torch.bool,device=w.device)
    best=torch.full_like(running,torch.inf,dtype=torch.float32)
    beta=10.
    for j in range(20):
        rec,_,new,_=step(w,s,a,[0,3],beta,.7,2)
        current=(w-rec).abs().mean((1,2),True).float()
        a=torch.where(running,new,a)
        running=running&(current<best)
        best=current
        beta*=1.01
    ids=(z*s+a).round().clamp(0,3)
    if check:
        for i,(q,r,k) in enumerate(ref):
            assert torch.equal(ids[i],q) and torch.equal(s[i],r) and torch.equal(a[i],k)
    out=((ids-a)*(1./s)).view_as(u)
    return (out.transpose(-1,-2) if key else out).transpose(1,2).reshape_as(x)
def action(x,act,H):
    return encode(x,act[1]=='k')
if __name__=='__main__':
    import sys,shutil,held38 as t,pilot38 as u
    tag,path=sys.argv[1].split('=',1)
    torch.manual_seed(5912)
    for key in [True,False]:encode(torch.randn(2,2,128,128,device='cuda').bfloat16().float(),key,True)
    print('matched independent proximal calls',flush=True)
    for study,examples in [('hexam',t.held),('hmath',t.math32.mathdata)]:
        u.action=action
        t.run38(tag,path,examples,['HQQ'],study+'39')
        obj=Path('measure38')/(tag+'_'+study+'39.csv')
        shutil.copy2(obj,Path('measure39')/obj.name)
