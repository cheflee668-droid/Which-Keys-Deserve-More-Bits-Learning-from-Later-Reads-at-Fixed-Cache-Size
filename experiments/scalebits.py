"""Equal-byte LUT of frozen-input losses for scale resolution and key upgrades.
Test different query precision regimes. No evaluation labels are used here."""
from selective import *
from scale_study import corpus
def streams(m,stage):
    T=32768
    if stage=='cal':return m.ids('validation',8192,8,12288),['validation']*8,LENS[:4]
    if stage=='test':return torch.cat([m.ids('test',T,6,0),m.ids('worked',T,6,0)]),['test']*6+['worked']*6,LENS
    docs='\n\n'.join(r['problem'].strip()+'\n'+r['solution'].strip() for r in corpus('math500.jsonl'))
    return torch.cat([m.ids('test',T,3,196608),m.ids('worked',T,1,196608),torch.tensor(m.tok.encode(docs,add_special_tokens=False).ids[:4*T]).reshape(4,T)]),['test']*3+['worked']+['math500']*4,LENS
def group(y,width,ls=False):
    z=y.unflatten(-1,(-1,width))
    b,s=hard(z)
    if ls:s=(b*z).sum(-1,True)/b.square().sum(-1,True).clamp_min(1)
    return (b*f16(s)).flatten(-2)
def grid(m,q,k,ends):
    # Process selected causal rows. One native target distribution per row.
    ix=torch.tensor([j for t in ends for j in range(t-8,t)],device=q.device)
    q=q.index_select(-2,ix)
    mask=torch.arange(k.shape[-2],device=q.device)[None,:]>ix[:,None]
    def lp(z):return torch.log_softmax(z.masked_fill(mask,-torch.inf),-1)
    p=lp((q@k.mT.unsqueeze(2))*(m.d**-.5))
    x=mix(q,m.depth);y=mix(k,m.depth)
    out={}
    def kl(a,t,key):
        z=lp((a@key.mT.unsqueeze(2))*(t/math.sqrt(m.d)))
        v=(p.exp()*(p-z).masked_fill(mask,0.)).sum(-1)
        return v.reshape(m.h,m.g,len(ends),8).mean((1,3))
    for bits in (4,3,2,8):
        t=x.abs().amax(-1,keepdim=True).clamp_min(1e-20)/(2**(bits-1)-1)
        a=torch.round(x/t)
        out[f'q{bits}_high']=kl(a,t,y)
        for w in ([m.d,64,32,16,8,4] if bits==4 else [m.d,16]):
            key='base' if w==m.d else 'g'+str(w)
            out[f'q{bits}_{key}']=kl(a,t,group(y,w))
            if bits==4:out[f'q{bits}_ls{w}']=kl(a,t,group(y,w,True))
        if bits==4:
            # Counterfactual: keep each new code but collapse group multipliers to a common mean.
            # A second control freezes coarse codes, then refits their scales at finer resolution.
            for w in [8,16]:
                z=y.unflatten(-1,(-1,w))
                b,s=hard(z)
                out['tied'+str(w)]=kl(a,t,(b*f16(s).mean(-2,True)).flatten(-2))
                old=hard(y)[0].unflatten(-1,(-1,w))
                step=(old*z).sum(-1,True)/old.square().sum(-1,True).clamp_min(1)
                out['fixed'+str(w)]=kl(a,t,(old*f16(step)).flatten(-2))
    return list(out),torch.stack(list(out.values()),-1).cpu().double().numpy()
@torch.inference_mode()
def run(name,path,stages):
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(float(os.getenv('CAP','.62')))
    m=Model(path)
    for stage in stages:
        ids,sources,ends=streams(m,stage)
        seq=m.param(m.root+'embed_tokens.weight')[ids].bfloat16()
        pos,cs=m.position(seq[:1].cuda())
        rows=[]
        for i in range(m.cfg.num_hidden_layers):
            l=m.layer(i);att=getattr(l,'self_attn',None)
            for j,host in enumerate(seq.split(1)):
                x=host.cuda()
                if att is not None:
                    q,k,v,g=components(att,l.input_layernorm(x),cs)
                    keys,obs=grid(m,q,k,ends)
                    assert np.isfinite(obs).all()
                    for h in range(m.h):
                        for z,t in enumerate(ends):
                            rows.append(dict(layer=i,head=h,corpus=sources[j],window=j,length=t,**dict(zip(keys,obs[h,z]))))
                    del q,k,v,g
                host.copy_(l(x,position_ids=pos,position_embeddings=cs));del x
            del att,l
            if i%4==3:log(name,stage,i,torch.cuda.max_memory_allocated()//1048576)
        record(D/(name+'_bits_'+stage+'.csv'),rows);del seq
        log('DONE',name,stage,len(rows))
if __name__=='__main__':run(*sys.argv[1].split('=',1),sys.argv[2:] or ['cal','test','check'])
