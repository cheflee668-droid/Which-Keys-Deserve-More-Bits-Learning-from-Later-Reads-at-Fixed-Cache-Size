"""Independent decoder passes with the selected discrete writes. Use tag=path, task and policies."""
from model21 import Standard,components
import transfer20 as t, kv8 as k, fit21 as g, pro10
import torch,sys,os,time,math,csv
from choose21 import getplans,read
from torch.nn import functional as F
def compile_map(plan,i,side,h):
    if plan is None:return []
    actions=[plan[i,j,side] for j in range(h)]
    u=[]
    for a in sorted(set(s[0]+('s' if s[1]=='9' else 'f') for s in actions)):
        ids=[j for j,x in enumerate(actions) if x[0]==a[0] and (x[1]=='9')==(a[1]=='s')]
        lam=9 if a[1]=='s' else torch.tensor([int(actions[j][1])/8 for j in ids],device='cuda').view(1,-1,1,1,1)
        u.append((a[0],torch.tensor(ids,device='cuda'),lam))
    return u
def rec(x,actions,H):
    if not actions:return x
    out=torch.empty_like(x)
    for axis,idx,lam in actions:
        z=x.index_select(1,idx) if len(idx)!=x.size(1) else x
        if isinstance(lam,int):y=next(g.apply(z,axis,H,[9]))
        else:
            v=g.groups(z@H if axis=='r' else z,axis=='t')
            c,s,a=g.interp(g.fields(v,.95 if axis=='r' else 1.),lam)
            y=g.restore(c*s+a,axis=='t')
            if axis=='r':y=y@H.T
        if len(idx)==x.size(1):return y
        out.index_copy_(1,idx,y)
    return out
def examples(m,tag,ds):
    if ds=='text':
        ids=torch.cat([v[0] for v in k.select(m,'text')])
        meta=sum([v[1] for v in k.select(m,'text')],[])
        b=int(os.getenv('EVAL_BATCH','4'))
        return [(z,meta[i*b:i*b+len(z)]) for i,z in enumerate(ids.split(b))]
    if ds=='stream':return t.longdata(m,ds)[:int(os.getenv('STREAMS','64'))]
    assert ds=='pro10'
    pro10.name=tag
    if tag=='q25':return t.zeros(m,ds)
    if tag=='mis':return pro10.batch(m,ds)
    enc=t.enc
    def turn(m,x):
        if tag=='ll':return [128000]+enc(m.tok,x+'\nAnswer:')
        return enc(m.tok,'<|im_start|>user\n'+x+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')
    pro10.inst=turn
    req=k.load(g.D/'pro10_sample.csv')
    full=pro10.rows()
    for a in req:a[tag]=len(pro10.prompt(m,full[int(a['row'])]))
    temp=k.load
    k.load=lambda path:req
    try:return pro10.batch(m,ds)
    finally:k.load=temp
@torch.inference_mode()
def run(tag,path,ds,title,methods):
    g.settings()
    m=Standard(path);H=k.matrix(m)
    data=examples(m,tag,ds)
    plans=getplans(read(g.D/(tag+'_cal21.csv')))
    plans['ref']=None
    score={'text':k.score,'pro10':pro10.score,'stream':t.longscore}[ds]
    E=m.param(m.root+'embed_tokens.weight')
    out=g.D/f'{tag}_{title}21_{ds}.csv'
    rows=read(out) if out.exists() else []
    left=[s for s in methods if s not in {r['method'] for r in rows}]
    T=max(len(seq[0]) for seq,_ in data)
    pos,cs=m.position(torch.zeros((1,T,1),device='cuda',dtype=torch.bfloat16))
    masks={seq.size(1):k.mask8(seq.size(1),'cuda') for seq,_ in data} if ds!='stream' else {}
    g.log('start',tag,ds,len(data),left)
    step=int(os.getenv('MAPBATCH','3'))
    for start in range(0,len(left),step):
        batch=left[start:start+step]
        states={s:[E[ids].bfloat16() for ids,_ in data] for s in batch}
        for i in range(m.cfg.num_hidden_layers):
            l=m.layer(i);att=getattr(l,'self_attn',None)
            if att is not None:
                original=att.forward
                def f(hidden_states,position_embeddings,**kw):
                    q,x,v,gate=components(att,hidden_states,position_embeddings)
                    n=(x.size(-2)-1)//64*64
                    a,b=(rec(z[:,:,:n],c,H) if n else z[:,:,:0] for z,c in zip((x,v),acts))
                    q=q.flatten(1,2).bfloat16()
                    if ds=='stream':
                        u=t.longatt(q,x.bfloat16(),v.bfloat16(),a.bfloat16(),b.bfloat16())
                    else:
                        u=F.scaled_dot_product_attention(q,torch.cat((a,x),2).bfloat16(),torch.cat((b,v),2).bfloat16(),attn_mask=masks[x.size(2)],enable_gqa=True)
                    u=u.transpose(1,2)
                    if gate is not None:u=u*gate.sigmoid()
                    return att.o_proj(u.flatten(2)),None
                att.forward=f
            for s,vals in states.items():
                if att is not None:acts=[compile_map(plans[s],i,side,m.h) for side in 'kv']
                for j,host in enumerate(vals):
                    n=host.size(1)
                    host.copy_(l(host.cuda(),position_ids=pos[:,:n],position_embeddings=tuple(z[...,:n,:] for z in cs)))
            if att is not None:att.forward=original;del f,original
            del att,l
            if i in (1,9,19,29,39):g.log(tag,ds,batch,i,torch.cuda.max_memory_allocated()//1048576)
        for s,vals in states.items():
            part=list(score(m,ds,data,vals,s))
            assert all(math.isfinite(float(z['loss'])) for z in part)
            rows.extend(part)
            k.record(out,rows)
            g.log('saved',tag,ds,s,len(part),sum(z['loss'] for z in part)/len(part),sum(z['match'] for z in part))
        del states,vals
    g.log('DONE',tag,ds,title)
if __name__=='__main__':
    run(*sys.argv[1].split('=',1),sys.argv[2],sys.argv[3],sys.argv[4:])
