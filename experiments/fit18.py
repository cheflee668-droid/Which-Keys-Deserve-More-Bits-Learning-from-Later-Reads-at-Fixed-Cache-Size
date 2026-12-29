"""Calibrate DEFECT pre-RoPE pair codebooks using the upstream optimizer.
DEFECT_ROOT points to a checkout at d85624747bb7142690e360226271831b8475699f.
"""
from gap_fit import Model,torch,sys,os,D,np,log,record,Path
ROOT=Path(os.getenv('DEFECT_ROOT','Defect18'))/'defect'
sys.path.insert(0,str(ROOT/'calibration'))
sys.path.insert(0,str(ROOT/'attention'))
from codebook import fit_kmeans2d
from allocate import allocate_global_bits
bits=(1,2,4,8)
def raw(att,x,m):
    b,t=x.shape[:2];d=m.d
    q=att.q_proj(x);k=att.k_proj(x).view(b,t,m.h,d)
    if hasattr(att,'q_norm'):
        q=att.q_norm(q.view(b,t,-1,d*2).chunk(2,-1)[0]);k=att.k_norm(k)
    return q.reshape(b,t,m.h,m.g,d),k
def pairs(x):
    # Upstream full-RoPE pairing on the two all-softmax models. For partial RoPE, keep the rotating and stationary blocks separate.
    if rotary==x.size(-1):return torch.stack(x.chunk(2,-1),-1)
    return torch.cat([torch.stack(t.chunk(2,-1),-1) for t in (x[...,:rotary],x[...,rotary:])],-2)
@torch.inference_mode()
def fit(name,path):
    m=Model(path); directory=D/f'def18_{name}';directory.mkdir(exist_ok=True)
    ids=m.ids('validation',2048,4,12288)
    x=m.param(m.root+'embed_tokens.weight')[ids].bfloat16()
    global rotary
    pos,cs=m.position(x[:1].cuda());rotary=cs[0].size(-1)
    log('rotating',rotary)
    I=[];errs=[];energies=[];steps=100;restarts=int(os.getenv('REST','4'))
    for i in range(m.cfg.num_hidden_layers):
        layer=m.layer(i)
        att=getattr(layer,'self_attn',None)
        if att is not None:
            I.append(i)
            target=directory/f'layer{i}.npz'
            if not target.exists():
                q,k=raw(att,layer.input_layernorm(x.cuda()),m)
                energy=pairs(q).float().square().sum(-1).mean((0,1,3)).flatten().cpu().numpy().astype(np.float64)
                points=pairs(k).reshape(ids.numel(),-1,2).float().contiguous()
                output=dict(energy=energy,restarts=restarts);errors=[]
                del q,k
                for b in bits:
                    res=fit_kmeans2d(points,2**b,pair_ids=np.arange(points.size(1)),device='cuda',iterations=steps,restarts=restarts,tolerance=1e-4,seed=42+i*100000+b)
                    errors.append(res.mse.numpy());output['c'+str(b)]=res.centers.numpy()
                    log(name,i,'b',b,'mean',round(float(res.mse.mean()),7),'peak',torch.cuda.max_memory_allocated()//1048576)
                del points
                np.savez(directory/'writing.npz',**output,errors=np.stack(errors,1))
                os.replace(directory/'writing.npz',target)
            with np.load(target) as data:
                assert int(data['restarts'])==restarts
                errs.append(data['errors']);energies.append(data['energy'])
        for row in x.split(2):row.copy_(layer(row.cuda(),position_ids=pos,position_embeddings=cs))
        del layer,att
    E=np.stack(errs);Q=np.stack(energies)
    out=np.zeros((len(I),len(Q[0]),4),dtype=np.float64)
    out[:]=E*Q[:,:,None]
    rows=[]
    for target in (4.,5.,5.5):
        a=allocate_global_bits(out,bits,target)
        s=np.array(a.assignments)
        assert s.mean()==target
        for j,i in enumerate(I):
            for h,b in enumerate(a.assignments[j]):
                rows.append(dict(model=name,layer=i,pair=h,target=target,bit=b,energy=Q[j,h],**{'mse'+str(u):E[j,h,k] for k,u in enumerate(bits)}))
        log(name,target,'allocation',[(u,int((s==u).sum())) for u in bits])
    record(D/(name+'_def18.csv'),rows)
    log('DONE',name)
if __name__=='__main__':
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(float(os.environ['CAP']))
    fit(*sys.argv[1].split('=',1))
