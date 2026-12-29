"""Fixed-payload causal cache replay. Exposes both native affine rules and upstream DEFECT encoders."""
from screen18 import *
from choose18 import load18,curves
from end_to_end import rotate
import numpy as np
from functools import lru_cache
import pro10 as pro
nativecomp=k.components
nativeLayer=k.Model.layer
nativeScore=k.score
nativeSelect=k.select
def layer(self,i):
    global current
    current=i
    return nativeLayer(self,i)
def comps(att,x,cs):
    global before,rope
    q,z,v,g=nativecomp(att,x,cs)
    if using_def:
        before=att.k_proj(x).reshape(len(x),x.shape[1],-1,att.head_dim)
        if hasattr(att,'k_norm'):before=att.k_norm(before)
        before=before.transpose(1,2)
        rope=cs
    return q,z,v,g
def score(m,ds,batches,states,label):
    for r in nativeScore(m,ds,batches,states,label):
        if ds in ('text','hold'):
            assert int(r['length'])==2048 and r['labels'] in (2047,1983)
            r['loss']=r['loss']*r['labels']/1983
            r['labels']=1983
        yield r
def adaptive(x,policy,side,H):
    ids=[layout[policy][current,j,side] for j in range(x.size(1))]
    if len(set(ids))==1:return writer(x,ids[0],H)
    out=torch.empty_like(x)
    for f in sorted(set(ids)):
        ind=[j for j,c in enumerate(ids) if c==f]
        out[:,ind]=writer(x[:,ind],f,H)
    return out
@lru_cache(maxsize=1)
def bands(name,i,target,d,r):
    a=np.array(assign[target,i])
    with np.load(D/f'def18_{name}'/f'layer{i}.npz') as store:
        result=[]
        for b in (1,2,4,8):
            idx=np.where(a==b)[0]
            if not len(idx):continue
            h=idx//(d//2);x=idx%(d//2)
            l=np.where(x<r//2,x,x+r//2)
            t=np.where(x<r//2,x+r//2,x+d//2)
            cent=torch.from_numpy(store['c'+str(b)][idx]).cuda().bfloat16().contiguous()
            result.append((b,*(torch.tensor(v,device='cuda',dtype=torch.int32) for v in (h,l,t)),cent))
    return result
def defect_keys(name,n,target):
    x=before[:,:,:n]
    B,H,N,d=x.shape
    r=rope[0].size(-1)
    out=torch.empty_like(x)
    cost=0
    for b,h,l,t,cent in bands(name,current,target,d,r):
        ids=Kern.quantize_pair_labels(x,h,l,t,cent,2**b,False)
        packed=Kern.pack_pair_labels(ids,b,64)
        cost+=packed.nbytes
        # The released decoder assumes pages divisible by 128. Read the actual packed 64-token labels.
        c=packed.permute(0,2,1,3).flatten(-2)
        if b!=8:c=torch.stack([(c>>u)&((1<<b)-1) for u in range(0,8,b)],-1).flatten(-2)
        if (target,current) not in verified:
            assert torch.equal(c,ids)
        pair=torch.arange(len(h),device=x.device)
        values=cent[pair[None,:,None],c.long()].transpose(1,2)
        m=out.transpose(1,2)
        m[:,:,h,l]=values[...,0];m[:,:,h,t]=values[...,1]
    verified.add((target,current))
    assert 8*cost==B*N*sum(assign[target,current])
    return rotate(out,tuple(a[...,:n,:] for a in rope)).float()
def defect_values(x,group):
    lab,scale,zero=Kern.quantize_value_int2(x.bfloat16(),group)
    c=torch.stack([(lab>>u)&3 for u in (0,2,4,6)],-1).flatten(-2)
    assert (lab.nbytes+scale.nbytes+zero.nbytes)*8==x.numel()*(2+16/group)
    y=(c.unflatten(-1,(-1,group)).float()*scale.float().unsqueeze(-1)+zero.float().unsqueeze(-1)).flatten(-2)
    return y
def encode(x,y,label,H):
    if label.startswith('def'):
        target={'def16':4.,'def32':5.,'def64':5.5,'defstd':4.,'defj':5.,'defc':5.,'defm':5.,'deft':5.}[label]
        a=defect_keys(name,x.size(2),target)
        if label in ('defc','defm','deft','defj'):
            b=adaptive(y,{'defj':'auto_joint','defc':'auto_cert','defm':'auto_mse','deft':'flex_a2'}[label],'v',H)
        else:b=defect_values(y,64 if label=='defstd' else int(label[3:]))
        return a,b
    return adaptive(x,label,'k',H),adaptive(y,label,'v',H)
def go(tag,path,task,selected):
    global name,using_def,layout,Kern,assign,verified
    name=tag;verified=set()
    ds,comment=task.split('/')
    layout=load18(D/f'{tag}_tight18.csv') if (D/f'{tag}_tight18.csv').exists() else load18(D/f'{tag}_cal18.csv')
    if any(z.endswith(('_kl','_plain','_sort','_only','_all','_axis','_gain')) for z in selected):
        layout.update(curves(k.load(D/f'{tag}_curve18.csv')))
    k.Model.layer=layer;k.encode=encode;k.components=comps
    k.score=score;k.select=nativeSelect
    if ds=='pro10':
        pro.name=name;k.select=pro.batch;k.score=pro.score
    using_def=any(s.startswith('def') for s in selected)
    if using_def:
        import fit18
        import importlib.util
        spec=importlib.util.spec_from_file_location("defect_kernels_local",fit18.ROOT/"attention"/"kernels.py")
        Kern=importlib.util.module_from_spec(spec)
        sys.modules[spec.name]=Kern
        spec.loader.exec_module(Kern)
        assign={}
        for r in k.load(D/(name+'_def18.csv')):
            a=assign.setdefault((float(r['target']),int(r['layer'])),[])
            assert len(a)==int(r['pair'])
            a.append(int(r['bit']))
        for t in [4.,5.,5.5]:
            assert np.mean([b for (u,i),arr in assign.items() if u==t for b in arr])==t
    k.run(tag+'_'+comment+'18',path,ds,selected)
if __name__=='__main__':
    go(*sys.argv[1].split('=',1),sys.argv[2],sys.argv[3:])
