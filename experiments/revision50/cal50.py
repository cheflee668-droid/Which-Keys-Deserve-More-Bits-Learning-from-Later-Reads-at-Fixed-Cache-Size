"""Template-matched key calibration. Offline application of the released tokenizers."""
from matched41 import *
from origin25 import save
from held38 import held
import dp43, score40, cal43, sys, json
from pathlib import Path
target=Path("measure50")
target.mkdir(exist_ok=True)

def prefix(m,tag):
    # Preserve training format. All scored text follows the header.
    if tag=='ll':
        assert m.cfg.bos_token_id==128000
        return [128000]
    task="Write a passage of text."
    if tag=='mis':
        assert m.cfg.bos_token_id==1
        # The v0.3 tokenizer uses [INST] and [/INST] IDs 3 and 4.
        assert m.tok.token_to_id('[INST]')==3 and m.tok.token_to_id('[/INST]')==4
        return [1,3]+m.tok.encode(task,add_special_tokens=False).ids+[4]
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(str(m.path),local_files_only=True)
    kw=dict(add_generation_prompt=True,tokenize=False)
    if m.cfg.model_type=='qwen3':kw['enable_thinking']=False
    rendered=tok.apply_chat_template([dict(role='user',content=task)],**kw)
    assert 'assistant' in rendered and 'user' in rendered
    return m.tok.encode(rendered,add_special_tokens=False).ids

def wrap(raw,head):
    assert len(head)<=64
    return torch.cat([torch.tensor(head)[None].expand(len(raw),-1),raw[:,:-len(head)]],1)

def store50(path,rows):
    tmp=path.with_suffix('.part')
    save(tmp,rows)
    tmp.replace(path)

def getplans(tag):
    a=np.load(target/(tag+'_plan50.npz'))
    return {k:torch.from_numpy(a[k].astype(np.int32)).cuda() for k in ['Flat','Paired','MSE','Head','Pool','Layer','Fixed','Uniform3','Pool3','Uniform4','Pool4']}

@torch.inference_mode()
def train(tag,path):
    g.settings()
    m=Checkpoint(path)
    header=prefix(m,tag)
    g.log(tag,'header',header)
    import time
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    times=[0.0,0.0]
    E=m.param(m.root+'embed_tokens.weight')
    ids=wrap(m.ids('validation',512,8,0),header)
    X=E[ids].bfloat16().cpu()
    del E
    pos,cs=m.position(X[:1].cuda())
    allcost=[];pool=[];means=[]
    for i in range(m.cfg.num_hidden_layers):
        layer=m.layer(i);att=layer.self_attn
        c=[];u=[];a=[]
        for j,x in enumerate(X.split(2)):
            h=x.cuda();v=layer.input_layernorm(h)
            q,K,_,_=components(att,v,cs)
            P=prekeys(att,v)
            if j<4:
                torch.cuda.synchronize()
                mid=time.perf_counter()
                data=score40.scores(P,q,K,cs,A.shift0(P,att))
                c.append(torch.stack([data[key].double() for key in ('Mass','Raw','Flat')]).cpu().numpy())
                a.append(P.mean((0,2)).cpu().numpy())
                torch.cuda.synchronize()
                times[0]+=time.perf_counter()-mid
            u.append(cal43.curves(P,q,K,cs,A.shift0(P,att)))
            x.copy_(layer(h,position_ids=pos,position_embeddings=cs))
        allcost.append(sum(c));pool.append(sum(u)[1]);means.append(np.mean(a,0))
        del layer,att
        if i%4==0:g.log('fit',tag,i)
    scores=np.array(allcost)
    assert np.isfinite(scores).all()
    before=time.perf_counter()
    plans={name:np.stack([A.allocate(z[j]) for z in scores]) for j,name in enumerate(('Paired','MSE','Flat'))}
    times[1]=time.perf_counter()-before
    curve=np.array(pool)
    plans['Head'],plans['Layer'],plans['Pool']=dp43.solve(curve,2)
    plans['Fixed']=np.full_like(plans['Pool'],2)
    for rate in (3,4):
        plans[f'Uniform{rate}']=np.full_like(plans['Pool'],rate)
        plans[f'Pool{rate}']=dp43.solve(curve,rate)[-1]
    torch.cuda.synchronize()
    store50(target/f'{tag}_cost50.csv',[dict(all_seconds=time.perf_counter()-start,scores_seconds=times[0],dp_seconds=times[1],peak_MiB=torch.cuda.max_memory_allocated()/2**20)])
    dst=target/f'{tag}_plan50.npz'
    with dst.with_suffix('.part').open('wb') as f:
        np.savez_compressed(f,**plans,header=header,means=means,scores=scores,curve=curve)
    dst.with_suffix('.part').replace(dst)
    stats=[]
    for key,y in plans.items():
        for i,arr in enumerate(y):
            assert y.sum()==y.size*(int(key[-1]) if key[-1].isdigit() else 2)
            stats.append(dict(method=key,layer=i,ones=int((arr==1).sum()),width=int(arr.sum()),
                              change=int((arr!=plans['Paired'][i]).sum()),header=' '.join(map(str,header))))
    store50(target/f'{tag}_maps50.csv',stats)
    g.log('DONE',tag)
if __name__=='__main__':train(*sys.argv[1].split('=',1))
