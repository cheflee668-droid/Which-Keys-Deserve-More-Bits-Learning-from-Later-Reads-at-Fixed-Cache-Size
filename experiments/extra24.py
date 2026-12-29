"""Factorial endpoints, ordinary least squares, recoding and counterfactual row bounds."""
from controls24 import *
from model21 import Standard,components
def stats(m,H,i,ds,q,K,V):
    B,h,T,d=K.shape
    ids=torch.arange(95,T,32,device=K.device)
    idx=torch.arange(T,device=K.device)[None]
    prefix=ids[:,None]//64*64>idx
    Q=q.index_select(-2,ids)*d**-.5
    z=(Q@K.mT.unsqueeze(2)).masked_fill(ids[:,None]<idx,-torch.inf)
    p=z.softmax(-1)
    base=z.logsumexp(-1)
    w=p*prefix
    def red(x):return x.double().flatten(2).sum(-1)
    if ds!='wiki':
        z64=z.double()
        Z=z64.unflatten(-1,(-1,64)).logsumexp(-1)
        p64=z64.softmax(-1)
        mass=p64.unflatten(-1,(-1,64)).sum(-1)
        def conditional(dx):
            e=((Q@dx.mT.unsqueeze(2))*prefix).double()
            u=(z64+e)
            D=(u.logsumexp(-1)-z64.logsumexp(-1))-(e*p64).sum(-1)
            delta=(u.unflatten(-1,(-1,64)).logsumexp(-1)-Z).nan_to_num(0.)
            return D,(mass*delta).sum(-1)-(e*p64).sum(-1)
    for side,x in [('k',K),('v',V)]:
        for ax in ('tfr' if side=='k' else 'fr'):
            cl=.95 if ax=='r' else 1.
            v=g.groups(x@H if ax=='r' else x,ax=='t')
            lo,hi=torch.aminmax(v.unflatten(-1,(2,32)),dim=-1)
            ends=torch.stack([lo,hi],-1)
            ends=(ends[:,:,:-64] if ax!='t' else ends[:,:,:,:-1])*cl
            ab=ends.abs().flatten(2)
            out={'maxabs':ab.amax(-1),'overflow':(ab>448).sum(-1),'fields':torch.ones_like(ab[:,:,0])*ab.size(-1)}
            probe=ds!='wiki' and ax=='t'
            if probe:
                lows=[];lowsplus=[]
                for y in g.apply(x,ax,H,range(9)):
                    _,u=conditional(y-x);lows.append(u)
                bound=torch.stack(lows).amin(0)
            for a in ('oabcdx' if ds=='wiki' else 'oabcdxwhu9'):
                y=restore(single(v,cl,a),ax,H)
                dx=y-x
                if side=='v':loss=(w@dx.unsqueeze(2)).square().sum(-1)
                else:
                    u=(Q@dx.mT.unsqueeze(2))*prefix
                    loss=(z+u).logsumexp(-1)-base-(p*u).sum(-1)
                out['d'+a]=red(loss)
                if probe and a in 'oabcd9x':
                    D,W=conditional(dx)
                    if a=='o':
                        improved=torch.minimum(bound,W)
                        lowsplus.append(improved)
                    if a in 'abcd':lowsplus.append(W)
                    if a in '9x':
                        out['total'+a]=red(D)
                        out['strict'+a]=red(D+1.e-8<bound)
                        out['ols'+a]=red(D+1.e-8<improved)
                        out['more'+a]=red(D+1.e-8<torch.stack(lowsplus).amin(0))
                        out['rows']=red(torch.ones_like(D))
            if probe:
                out['floor']=red(bound)
                out['floorO']=red(improved)
                out['floorC']=red(torch.stack(lowsplus).amin(0))
            array=torch.stack(list(out.values()),-1).cpu().tolist()
            for j in range(B):
                for head,zs in enumerate(array[j]):
                    yield (i,head,side,ax,ds),dict(zip(out,zs))
@torch.inference_mode()
def measure(tag,path):
    g.settings();m=Standard(path);H=k.matrix(m)
    E=m.param(m.root+'embed_tokens.weight')
    sources=[('wiki',m.ids('validation',2048,16,12288))]
    sources.extend((y,m.ids(ds,32768,6,0)[:,2048:4096]) for ds,y in [('test','heldwiki'),('worked','heldgsm')])
    batches=[(s,E[q].bfloat16()) for s,z in sources for q in z.split(2)]
    pos,cs=m.position(batches[0][1][:1].cuda())
    storage={}
    for i in range(m.cfg.num_hidden_layers):
        layer=m.layer(i)
        for ds,st in batches:
            x=st.cuda();q,K,V,_=components(layer.self_attn,layer.input_layernorm(x),cs)
            for key,z in stats(m,H,i,ds,q,K,V):
                acc=storage.setdefault(key,{})
                for j,v in z.items():
                    assert math.isfinite(v)
                    acc[j]=max(acc.get(j,0),v) if j=='maxabs' else acc.get(j,0)+v
            st.copy_(layer(x,position_ids=pos,position_embeddings=cs))
            del q,K,V,x
        del layer
        if (i+1)%4==0:g.log(tag,i+1,'layers',torch.cuda.max_memory_allocated()//1048576)
    keys=sorted(set().union(*(z.keys() for z in storage.values())))
    table=[dict(layer=i,head=h,side=s,axis=a,source=ds,**{j:z.get(j,'') for j in keys}) for (i,h,s,a,ds),z in storage.items()]
    dest=g.D/f'{tag}_extra24.csv'
    tmp=dest.with_suffix('.partial')
    k.record(tmp,table);tmp.replace(dest)
    g.log('DONE extra',tag,len(table))
if __name__=='__main__':measure(*sys.argv[1].split('=',1))
