"""Shared native states, full causal KL and reader lag, using the archived writers."""
from trade32 import *
import trade32, long29
from pathlib import Path
def compress(tag,i,att,P,q,cs):
    b=att.k_proj.bias
    b=P.new_zeros(1,P.size(1),1,128) if b is None else b.view(1,-1,1,128).float()
    choose,f,a,_=decision(P,b,q,cs,'Odds')
    raw=P.unflatten(2,(-1,64)).transpose(-1,-2)
    mse=lambda y:(raw-y.bfloat16().float()).square().mean(-1,True)
    mm=mse(a)<mse(f)
    first=anchor(P,b)
    def rk(j):
        x=reassemble(j)
        x[:,:,:64]=first
        return rotate(x,cs).float()
    d=long29.d
    d.current=i;d.before=P.bfloat16();d.rope=cs
    return {'First':rk(f),'Min':rk(torch.where(mm,a,f)),'Keys':rk(torch.where(choose,a,f)),'D64':d.defect_keys(tag,P.size(2),5.5)}
def batches(m,tag,mode):
    if mode=='Long':
        return torch.cat([m.ids(ds,8192,12,8192) for ds in ['test','worked']])
    return torch.cat([x for x,_ in {'Original':e.examples,'Exam':trade32.fresh,'Math':math32.mathdata,'Stories':stories}[mode](m,tag,'text')])
def logprob(q,keys):
    return (q@keys.transpose(-1,-2))*(128**-.5)
def measure(q,K,rec):
    # Two reads per completed block. Current partial block is uncompressed.
    L=K.shape[2]
    idx=torch.arange(95,L,32,device=K.device)
    if L>2048:idx=idx[::8]
    z=logprob(q.index_select(3,idx).flatten(2,3),K)
    col=torch.arange(L,device=q.device)
    mask=(col[None,:]<=idx[:,None]).repeat(q.size(2),1)
    past=(col[None,:]<(idx//64*64)[:,None]).repeat(q.size(2),1)
    z=z.masked_fill(~mask,-1.e30)
    lp=z.log_softmax(-1)
    out={}
    for name,Y in rec.items():
        lq=torch.where(past,logprob(q.index_select(3,idx).flatten(2,3),Y),z).log_softmax(-1)
        out[name]=(lp.exp()*(lp-lq)).sum(-1).mean(-1)*1000
    return out
def delay(q,K,rec):
    b,h,groups=q.shape[:3]
    # Fixed set of 31 sealed blocks, 4 queries per reader and displacement.
    sel=slice(64,2048)
    ans={}
    for lag in [1,8,32,96]:
        readers=q[:,:,:,64*lag+64:64*lag+2048]
        lp=probe(readers,K[:,:,sel]).log_softmax(-1)
        for name,Y in rec.items():
            lq=probe(readers,Y[:,:,sel]).log_softmax(-1)
            ans[name+str(lag)]=(lp.exp()*(lp-lq)).sum(-1).mean((-1,-2))*1000
    return ans
class Continuation:
    def __init__(self,m,X,labels):
        self.m=m
        self.H=k.matrix(m)
        self.labels=labels[:,8129:]
        self.y={s:X[:,-64:].contiguous().clone() for s in ['First','Min','Keys','D64','Joint','Native']}
    def step(self,layer,j,P,q,K,v,rec,cs,pos):
        from torch.nn.attention.bias import causal_lower_right
        att=layer.self_attn
        origatt=att.forward
        V=value(v,'F',self.H).bfloat16()
        Vjoint=(routes(P,q,cs,v@self.H,'Joint')[0]@self.H.T).bfloat16()
        Vdef=long29.d.defect_values(v,64).bfloat16()
        mask=causal_lower_right(64,8192)
        def reader(hidden_states,position_embeddings,**kw):
            q1,s,t,_=components(att,hidden_states,position_embeddings)
            a=F.scaled_dot_product_attention(q1.flatten(1,2).bfloat16(),
                  torch.cat((K0,s.bfloat16()),2),torch.cat((V0,t.bfloat16()),2),
                  attn_mask=mask,enable_gqa=True)
            return att.o_proj(a.transpose(1,2).flatten(2)),None
        att.forward=reader
        for mode,Y in self.y.items():
            K0=(K if mode=='Native' else rec['Keys' if mode=='Joint' else mode])[:,:,:8128].bfloat16()
            V0={'Native':v,'Joint':Vjoint,'D64':Vdef}.get(mode,V)[:,:,:8128].bfloat16()
            Y[j:j+1].copy_(layer(Y[j:j+1].cuda(),position_ids=pos[:,8128:],position_embeddings=tuple(z[:,8128:] for z in cs)))
        att.forward=origatt
    def finish(self,dest,tag):
        m=self.m; head=m.head();norm=k.weights(m)
        rows=[]
        for j,labels in enumerate(self.labels):
            row={'item':j,'corpus':'wiki' if j<12 else 'gsm'}
            for mode,Y in self.y.items():
                logits=k.final_logits(Y[j,:-1].cuda(),m,norm,head)
                row[mode]=F.cross_entropy(logits,labels.cuda()).item()
            rows.append(row)
        save(dest/(tag+'_tail.csv'),rows)

@torch.inference_mode()
def main36(tag,path):
    g.settings()
    long29.setup(tag)
    m=Checkpoint(path)
    assert m.cfg.max_position_embeddings>=8192
    print(torch.__version__,torch.cuda.get_device_name(),tag,flush=True)
    dest=Path('measure36')
    dest.mkdir(exist_ok=True)
    panels=['Long','Original','Stories','Math','Exam']
    E=m.param(m.root+'embed_tokens.weight')
    states={mode:E[batches(m,tag,mode)].bfloat16().contiguous() for mode in panels}
    tail=Continuation(m,states["Long"],batches(m,tag,"Long"))
    del E
    print([(p,tuple(x.shape)) for p,x in states.items()],flush=True)
    rows=[]
    for i in range(m.cfg.num_hidden_layers):
        layer=m.layer(i); att=layer.self_attn
        for mode,X in states.items():
            values=[]
            b={8192:1,2048:4,512:12,192:16}[X.size(1)]
            for j,x0 in enumerate(X.split(b)):
                x=x0.cuda()
                pos,cs=m.position(x)
                norm=layer.input_layernorm(x)
                q,K,v,_=components(att,norm,cs)
                P=prekeys(att,norm)
                rec=compress(tag,i,att,P,q,cs)
                out=measure(q,K,rec)
                if mode=='Long':
                    out.update(delay(q,K,rec))
                    tail.step(layer,j,P,q,K,v,rec,cs,pos)
                values.append(torch.stack(list(out.values()),-1))
                del norm,q,K,v,P,rec
                x0.copy_(layer(x,position_ids=pos,position_embeddings=cs))
                del x
            arr=torch.cat(values)
            assert torch.isfinite(arr).all()
            for j,block in enumerate(arr.tolist()):
                for h,z in enumerate(block):
                    rows.append(dict(panel=mode,layer=i,head=h,item=j,**{k:format(v,'.9g') for k,v in zip(out,z)}))
        print('layer',i,tag,'MiB',torch.cuda.max_memory_allocated()/2**20,flush=True)
        del att,layer
    for mode in panels:
        save(dest/(tag+'_'+mode+'_kl.csv'),[z for z in rows if z['panel']==mode])
    tail.finish(dest,tag)
    print('DONE',tag,flush=True)
if __name__=='__main__':main36(*sys.argv[1].split('=',1))
