"""Fixed-key precision selection and local intervention. No test-set fitting."""
from gap_fit import *
from pathlib import Path
LENS=[512,2048,4096,8192,16384,32768]
RULES=['max','mean','gain','robust','first','random']
def readcov(name):
    with open(D/(name+'_mp_cal.csv')) as f:rows=list(csv.DictReader(f))
    return rows
def choose(rows, budget=None, skip=None):
    # d>0 means that keeping the BF16 post-RoPE key helps at fixed, rounded query.
    ids=sorted({(int(r['layer']),int(r['head'])) for r in rows})
    n=len(ids)
    if budget is None:budget=math.ceil(n/8)
    a=np.full((8,n,4,2),np.nan)
    for r in rows:
        a[int(r['block']),ids.index((int(r['layer']),int(r['head']))),LENS.index(int(r['length']))]=float(r['max']),float(r['high'])
    assert np.isfinite(a).all()
    if skip is not None:a=np.delete(a,skip,axis=0)
    x=a.mean(0)
    q=x[...,0];reduction=q-x[...,1]
    scores=[np.zeros(n),q.mean(1),reduction.mean(1),reduction.min(1),-np.arange(n),np.random.default_rng(6184).random(n)]
    ans=[]
    for j,(i,h) in enumerate(ids):
        out=dict(layer=i,head=h,mean_error=scores[1][j],mean_gain=scores[2][j],worst_gain=scores[3][j])
        for meth,sc in zip(RULES,scores):
            top=np.argsort(-sc,kind='stable')[:budget]
            out[meth]=int(meth!='max' and j in top)
        ans.append(out)
    return ans
def masks(name,device='cuda'):
    ans=choose(readcov(name))
    return {i:{m:torch.tensor([r[m] for r in ans if r['layer']==i],device=device,dtype=torch.bool) for m in RULES} for i in sorted(set(r['layer'] for r in ans))}
def risks(mdl,q,k,v,ends):
    ix=torch.tensor([j for t in ends for j in range(t-8,t)],device=q.device)
    q=q.index_select(-2,ix)
    mask=torch.arange(k.shape[-2],device=q.device)[None,:]>ix[:,None]
    def lp(z):return torch.log_softmax(z.masked_fill(mask,-torch.inf),-1)
    p=lp((q@k.mT.unsqueeze(2))*(mdl.d**-.5))
    a,t=hard(mix(q,mdl.depth));y=mix(k,mdl.depth)
    b,s=hard(y)
    target=p.exp()@v.unsqueeze(2)
    def agg(z):return z.reshape(mdl.h,mdl.g,len(ends),8).mean((1,3))
    arr=[]
    for kk in [b*f16(s),y]:
        l=lp((a@kk.mT.unsqueeze(2))*(t/math.sqrt(mdl.d)))
        kl=(p.exp()*(p-l).masked_fill(mask,0.)).sum(-1)
        val=l.exp()@v.unsqueeze(2)
        arr.extend([agg(kl),agg((val-target).square().sum(-1)),agg((l.argmax(-1)!=p.argmax(-1)).float())])
    arr.append(agg(target.square().sum(-1)))
    return torch.stack(arr,-1).cpu().double().numpy()
@torch.inference_mode()
def run(name,path,mode):
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(float(os.getenv('CAP','.45')))
    mdl=Model(path)
    e=mdl.param(mdl.root+'embed_tokens.weight')
    for stage,streams,T,n,off in [('cal',['validation'],8192,8,12288),('local',['test','worked'],32768,6,0)]:
        if mode not in ('all',stage):continue
        ends=[t for t in LENS if t<=T]
        ids=torch.cat([mdl.ids(ds,T,n,off) for ds in streams])
        seq=e[ids].bfloat16()
        pos,cs=mdl.position(seq[:1].cuda())
        rows=[]
        for i in range(mdl.cfg.num_hidden_layers):
            layer=mdl.layer(i)
            att=getattr(layer,'self_attn',None)
            for j,host in enumerate(seq.split(1)):
                x=host.cuda()
                if att is not None:
                    q,k,v,gate=components(att,layer.input_layernorm(x),cs)
                    loss=risks(mdl,q,k,v,ends)
                    assert np.isfinite(loss).all()
                    for h in range(mdl.h):
                        for l,t in enumerate(ends):
                            rows.append(dict(layer=i,head=h,corpus=streams[j//n],block=j%n,length=t,**dict(zip(['max','mse0','flip0','high','mse1','flip1','energy'],loss[h,l]))))
                    del q,k,v,gate
                host.copy_(layer(x,position_ids=pos,position_embeddings=cs))
                del x
            del layer,att
            log(name,stage,i,torch.cuda.max_memory_allocated()//1048576)
        record(D/(name+'_mp_'+stage+'.csv'),rows)
        if stage=='cal':
            ans=choose(rows)
            record(D/(name+'_mp_plan.csv'),ans)
            for m in RULES[1:4]:log(m,[(r['layer'],r['head']) for r in ans if r[m]])
        log('DONE',name,stage,len(rows),hashlib.sha256(ids.numpy().tobytes()).hexdigest())
if __name__=='__main__':run(*sys.argv[1].split('=',1),sys.argv[2] if len(sys.argv)>2 else 'all')
