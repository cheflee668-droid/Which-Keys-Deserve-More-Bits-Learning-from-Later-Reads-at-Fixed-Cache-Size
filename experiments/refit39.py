# Long final-quarter likelihood after fully compressed prefill.
from recall39 import *
import causal37,mread37,hashlib
import json,os
from pathlib import Path
def mathdata(m,tag,ds):
    path=Path(os.getenv('MATH32',str(g.D.parent/'bench'/'math500.jsonl')))
    lines=path.read_bytes()
    g.log('math',hashlib.sha256(lines).hexdigest())
    buf=[];seq=[];first=0
    for j,line in enumerate(lines.decode().splitlines()):
        row=json.loads(line)
        buf+=m.tok.encode(row['problem']+'\n'+row['solution']+'\n\n',add_special_tokens=False).ids
        if len(buf)<512:continue
        seq.append((torch.tensor(buf[:512]),('math'+str(first)+'_'+str(j),len(seq),0)))
        first=j+1
        buf=[]
        if len(seq)==104:break
    assert len(seq)==104,len(seq)
    return torch.stack([t for t,_ in seq[96:104]]),seq[96][1][0],seq[103][1][0]
@torch.inference_mode()
def fit(tag,m):
    w=m.ids('validation',512,16,0)
    ma,begin,end=mathdata(m,tag,None)
    all_ids=torch.cat((w,ma))
    E=m.param(m.root+'embed_tokens.weight')
    batches=[E[x].bfloat16() for x in all_ids.split(2)]
    pos,cs=m.position(batches[0][:1].cuda())
    rows=[]
    selection={'Mass':[0,1,2,3],'Repeat':[4,5,6,7],'Mathcal':[8,9,10,11],'Blend':[0,1,8,9]}
    for name in selection:
        if name!='Mass':A.layouts[name]=torch.empty_like(A.layouts['Mass'])
    for i in range(m.cfg.num_hidden_layers):
        l=m.layer(i);att=l.self_attn
        costs=[]
        for j,x in enumerate(batches):
            X=x.cuda();u=l.input_layernorm(X)
            q,K,_,_=components(att,u,cs)
            P=prekeys(att,u)
            costs.append(A.scores(P,q,K,cs,A.shift0(P,att))['Mass'])
            x.copy_(l(X,position_ids=pos,position_embeddings=cs))
        for name,ids in selection.items():
            total=sum(costs[j] for j in ids)
            plan=torch.as_tensor(A.allocate(total.cpu().numpy()),device='cuda')
            if name=='Mass':assert torch.equal(A.layouts[name][i],plan)
            else:A.layouts[name][i].copy_(plan)
            for h in range(m.h):
                rows.append(dict(model=tag,layer=i,head=h,method=name,changed=int((A.layouts['Mass'][i,h]!=plan[h]).sum()),bits='w'+''.join(map(str,plan[h].tolist())),first=begin,last=end))
        del att,l
    save(g.D/'measure39'/f'{tag}_calmaps39.csv',rows)
    g.log('verified original calibration and refit',tag)
def calcache(mode,att,X,q,K,v,pre,H,tag,i):
    pk=prekeys(att,X)
    rec=A.reconstruct(pk,A.shift0(pk,att),A.layouts[mode][i])
    return rotate(rec,pre).bfloat16(),value(v,'F',H).bfloat16()
@torch.inference_mode()
def run(tag,path):
    g.settings();m=Checkpoint(path);H=k.matrix(m)
    A.prepare(tag);fit(tag,m)
    tokens=mread37.batches(m,tag,'Long')
    ids=[*range(6),*range(12,18)]
    tokens=tokens[ids]
    n=len(tokens)
    E=m.param(m.root+'embed_tokens.weight')
    states={mode:E[tokens].bfloat16().contiguous() for mode in ['Repeat','Mathcal','Blend']}
    del E
    pos,cs=m.position(torch.zeros((1,8192,1),device='cuda',dtype=torch.bfloat16))
    pre=tuple(z[:,:8128] for z in cs)
    for i in range(m.cfg.num_hidden_layers):
        layer=m.layer(i);att=layer.self_attn
        original=att.forward
        def attention(hidden_states,position_embeddings,**kw):
            q,K,V,_=components(att,hidden_states,position_embeddings)
            convert=calcache
            enc=convert(mode,att,hidden_states[:,:8128],q[:,:,:,:8128],K[:,:,:8128],V[:,:,:8128],pre,H,tag,i)
            y=longatt(q.flatten(1,2).bfloat16(),K.bfloat16(),V.bfloat16(),*enc)
            return att.o_proj(y.transpose(1,2).flatten(2)),None
        att.forward=attention
        for mode,X in states.items():
            for j in range(n):
                X[j:j+1].copy_(layer(X[j:j+1].cuda(),position_ids=pos,position_embeddings=cs))
        att.forward=original
        g.log(tag,'layer',i,torch.cuda.max_memory_allocated()//1048576)
        del original,att,layer
    head=m.head();norm=k.weights(m);rows=[]
    for j,x in enumerate(tokens):
        for mode,X in states.items():
            losses=[]
            for k0 in range(6143,8191,128):
                logits=k.final_logits(X[j,k0:k0+128].cuda(),m,norm,head)
                losses.append(F.cross_entropy(logits,x[k0+1:k0+129].cuda(),reduction='none').cpu())
            y=torch.cat(losses).double()
            assert len(y)==2048 and torch.isfinite(y).all()
            rows.append(dict(item=ids[j],sha=hashlib.sha256(x.numpy().tobytes()).hexdigest(),mode=mode,loss=y.mean().item(),labels=len(y)))
    save(g.D/'measure39'/f'{tag}_refit39.csv',rows)
    g.log('DONE',tag)
if __name__=='__main__':run(*sys.argv[1].split('=',1))
