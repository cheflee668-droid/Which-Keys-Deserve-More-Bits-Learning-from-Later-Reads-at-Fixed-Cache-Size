"""Paired teacher-forced math answer NLL and ARC option scoring. No answer in ARC prompts."""
from mp_aime import *
from scale_study import corpus
import string
def inst(m,q):
    return enc(m.tok,chat(q)) if m.hybrid else [1,3]+enc(m.tok,q)+[4]
def questions(m,ds):
    if ds=='arc':
        for j,x in enumerate(corpus('arc.parquet')):
            letters=string.ascii_uppercase[:len(x['choices']['text'])]
            correct=x['choices']['label'].index(x['answerKey'])
            question='Choose the correct option. Output only its letter.\n'+x['question'].strip()+'\n'+'\n'.join(f'{c}. {o}' for c,o in zip(letters,x['choices']['text']))
            ids=inst(m,question)
            cand=[enc(m.tok,c) for c in letters]
            assert all(len(w)==1 for w in cand),cand
            yield ids,('arc',j,[len(ids)-1],[correct],[w[0] for w in cand])
    else:
        for d,j,q,a in problem_sets():
            ids=inst(m,'Give only the final answer. Do not include reasoning or units.\n'+q)
            target=enc(m.tok,a)
            assert target
            yield ids+target[:-1],(d,j,list(range(len(ids)-1,len(ids)+len(target)-1)),target,[])
def batchset(m,ds):
    items=sorted(questions(m,ds),key=lambda x:len(x[0]))
    if ds=='arc':assert len(items)==1172
    else:assert len(items)==1909
    groups=[]
    for j in range(0,len(items),12):
        part=items[j:j+12]
        T=len(part[-1][0])
        groups.append((torch.tensor([ids+[0]*(T-len(ids)) for ids,_ in part]),[rec for _,rec in part]))
    return groups
@torch.inference_mode()
def run(name,path,ds,methods):
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(float(os.getenv('CAP','.24')))
    mdl=Model(path)
    p=masks(name)
    B=int(os.getenv('SHORT_B','3072'))
    layers=sorted(p)
    H=matrix(mdl)
    E=mdl.param(mdl.root+'embed_tokens.weight')
    grid=methods.split(',')
    variants={}
    for m in grid:
        variants[m]=next((v for v in variants if m!='ref' and v!='ref' and all(torch.equal(z[v],z[m]) for z in p.values())),m)
    log('maps',variants)
    groups=batchset(mdl,ds)
    T=max(x.size(1) for x,_ in groups)
    states={m:[E[x].bfloat16() for x,_ in groups] for m in grid if m==variants[m]}
    log('jobs',ds,len(groups),T,sum(x.numel() for x,_ in groups))
    rows=[]
    pos,cs=mdl.position(torch.zeros((1,T,1),device='cuda',dtype=torch.bfloat16))
    for i in range(mdl.cfg.num_hidden_layers):
        l=mdl.layer(i)
        att=getattr(l,'self_attn',None)
        if att is not None:
            original=att.forward
            def f(hidden_states,position_embeddings,**kwargs):
                q,k,v,g=components(att,hidden_states,position_embeddings)
                if method!='ref':
                    q,k=makeqk(q,k,p[i][method][None,:,None,None],H)
                y=F.scaled_dot_product_attention(q.flatten(1,2).bfloat16(),k.bfloat16(),v.bfloat16(),is_causal=True,enable_gqa=True)
                y=y.transpose(1,2)
                if g is not None:y=y*g.sigmoid()
                return att.o_proj(y.flatten(2)),None
            att.forward=f
        for method,values in states.items():
            for j,host in enumerate(values):
                if i<layers[0] and method!=grid[0]:
                    host.copy_(states[grid[0]][j]);continue
                t=host.size(1)
                for z in host.split(max(1,B//t)):
                    x=z.cuda()
                    z.copy_(l(x,position_ids=pos[:,:t],position_embeddings=tuple(o[...,:t,:] for o in cs)))
                    del x
        if att is not None:
            att.forward=original
            del f,original
        del att,l
        log(name,ds,i,torch.cuda.max_memory_allocated()//1048576)
    head=mdl.head();n=weights(mdl)
    for method in grid:
        for (_,meta),blk in zip(groups,states[variants[method]]):
            batch=torch.cat([z[rec[2]] for z,rec in zip(blk,meta)]).cuda()
            logits=torch.cat([final_logits(x,mdl,n,head).cpu() for x in batch.split(128)])
            offset=0
            for d,j,ix,target,opts in meta:
                k=len(ix);pred=logits[offset:offset+k]
                offset+=k
                if opts:pred=pred[:,opts]
                y=torch.tensor(target)
                loss=F.cross_entropy(pred,y,reduction='mean')
                rows.append(dict(dataset=d,index=j,method=method,labels=k,nll=float(loss),match=int(torch.equal(pred.argmax(-1),y)),answer=target[0] if opts else -1,pick=int(pred[0].argmax()) if opts else -1))
    record(D/(name+'_mp_short_'+ds+'.csv'),rows)
    log('DONE short',name,ds,len(rows))
if __name__=='__main__':
    import fcntl
    name,path=sys.argv[1].split('=',1)
    ds=sys.argv[2];grid=sys.argv[3]
    stem=name+'_mp_short_'+ds
    with (D/(stem+'.lock')).open('a') as lease:
        try:fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            log('Already running',stem);sys.exit(0)
        if (D/(stem+'.csv')).exists():
            with (D/(stem+'.csv')).open() as f: previous=list(csv.DictReader(f))
            if len(previous)==(1172 if ds=='arc' else 1909)*len(grid.split(',')) and {r['method'] for r in previous}==set(grid.split(',')):
                log('Complete',stem);sys.exit(0)
        run(name,path,ds,grid)
