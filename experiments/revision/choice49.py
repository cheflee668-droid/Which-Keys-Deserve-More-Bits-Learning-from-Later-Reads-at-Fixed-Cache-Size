"""Two-example MMLU-Pro. Fixed compressed length, matched test IDs, native BOS."""
from matched41 import *
import pro10, kivi39, long29, random, string, sys, itertools
from origin25 import save
from collections import defaultdict
from control49 import root49
def cases(tag,m):
    from tokenizers import Tokenizer
    import os
    other='ll' if tag=='mis' else 'mis'
    tok={tag:m.tok,other:Tokenizer.from_file(str(Path(os.environ['OTHER_MODEL'])/'tokenizer.json'))}
    def encode(key,text):return tok[key].encode(text,add_special_tokens=False).ids
    letters=[encode(tag,(' ' if tag=='ll' else '')+x) for x in 'ABCDEFGHIJ']
    assert all(len(o)==1 for o in letters)
    data=pro10.rows()
    sample=read(g.D/'pro10_sample.csv')
    subjects=defaultdict(list)
    for x in sample:subjects[x['subject']].append(int(x['row']))
    def render(i):
        x=data[i]
        return x['question'].strip()+'\n'+'\n'.join(f'{c}. {o}' for c,o in zip(string.ascii_uppercase,x['options']))+'\nAnswer:'
    special={'ll':[128000],'mis':[1,3]}
    assert m.cfg.bos_token_id==special[tag][0]
    demos={k:{j:encode(k,render(j)+' '+data[j]['answer']+'\n\n') for v in subjects.values() for j in v[:20]} for k in tok}
    pre={k:special[k]+encode(k,'Choose the correct option. Output only its letter.\n') for k in tok}
    prompts=[];meta=[]
    for subject,v in sorted(subjects.items()):
        taken=0
        for j in v[20:]:
            assert j not in demos[tag]
            r=data[j];pair={};tail={}
            for model in ('ll','mis'):
                tail[model]=encode(model,render(j))+([4] if model=='mis' else [])
                rng=random.Random(4949+j)
                def choose(pool):
                    q=list(pool);rng.shuffle(q)
                    for a,b in itertools.permutations(q,2):
                        n=len(pre[model])+len(demos[model][a])+len(demos[model][b])+len(tail[model])
                        if 513<=n<=576:return a,b
                pair[model]=choose(v[:20]) or choose(demos[model])
            if not all(pair.values()):continue
            a,b=pair[tag]
            ids=pre[tag]+demos[tag][a]+demos[tag][b]+tail[tag]
            assert 513<=len(ids)<=576
            meta.append(dict(item=r['question_id'],subject=subject,n=len(ids),a=a,b=b,
                sha=hashlib.sha256(torch.tensor(ids).numpy().tobytes()).hexdigest(),target=int(r['answer_index'])))
            prompts.append(ids+[0]*(576-len(ids)))
            taken+=1
            if taken==40:break
        assert taken==40,subject
    assert len(prompts)==560 and len({r['item'] for r in meta})==560
    return torch.tensor(prompts),meta,[o[0] for o in letters]
@torch.inference_mode()
def run49(tag,path):
    g.settings();m=Checkpoint(path)
    ids,meta,opts=cases(tag,m)
    g.log('prompts',len(meta),meta[0]['n'])
    T=512;bs=8;D=m.cfg.num_hidden_layers
    H=k.matrix(m);plans={**A.loadplan(tag),**load40(tag)}
    fixed=torch.full((m.h,128),2,device="cuda",dtype=torch.int32)
    cs0=torch.load(out/(tag+'_chan41.pt'),map_location='cpu',weights_only=True)
    bits=torch.load(out/(tag+'_alloc41.pt'),map_location='cpu',weights_only=True)
    long29.setup(tag);d=long29.d
    E=m.param(m.root+'embed_tokens.weight')
    X0=E[ids].bfloat16().cpu()
    del E
    pref=X0[:,:T].contiguous()
    names=['BF','First','Raw','Flat','Paired','ChanMix','MixKVQ','AATC','KIVI','D64','AK','MXV']
    states={key:X0[:,T:].contiguous().clone() for key in names}
    del X0
    pos,cs=m.position(torch.zeros(1,T+64,1,dtype=torch.bfloat16,device='cuda'))
    pre=tuple(c[:,:T] for c in cs);suf=tuple(c[:,T:] for c in cs)
    mask=causal_lower_right(64,T+64)
    mx=mxinit(m.cfg,T=T)
    cap=80*T*m.h*D;aa_cost=0
    for i in range(D):
        layer=m.layer(i);att=layer.self_attn;orig=att.forward
        chanunits=cminit(m.cfg,cs0,i,True);units=mod41(m,att,i,tag,bits)
        def predict(hidden_states,position_embeddings,**kw):
            q,K,V,_=components(att,hidden_states,position_embeddings)
            h=F.scaled_dot_product_attention(q.flatten(1,2).bfloat16(),torch.cat([kk,K.bfloat16()],2),torch.cat([vv,V.bfloat16()],2),attn_mask=mask,enable_gqa=True)
            return att.o_proj(h.transpose(1,2).flatten(2)),None
        for j in range(0,len(ids),bs):
            sl=slice(j,j+bs)
            X=pref[sl].cuda();U=layer.input_layernorm(X)
            q,K,V,_=components(att,U,pre)
            pref[sl].copy_(layer(X,position_ids=pos[:,:T],position_embeddings=pre))
            P=prekeys(att,U);bias=A.shift0(P,att)
            pv=packed_value(V,H)
            mk,mv=mxround(mx,q,K,V)
            ak,av,sz=aarogram(units,att,U,pre)
            if j==0:aa_cost+=sz//bs
            d.current=i;d.before=P.bfloat16();d.rope=pre
            dk=d.defect_keys(tag,T,5.5);dv=d.defect_values(V,64)
            histories={'BF':(K,V),'MixKVQ':(mk,mv),'ChanMix':(cmround(chanunits[0],K),cmround(chanunits[1],V)),
                       'KIVI':(kivi39.encode(K,True),kivi39.encode(V,False)),'D64':(dk,dv),
                       'AATC':(ak,av),'AK':(ak,pv),'MXV':(mk,pv)}
            for method in ('First','Paired','Raw','Flat'):
                widths=fixed if method=='First' else plans['Mass' if method=='Paired' else method][i]
                histories[method]=(rotate(A.reconstruct(P,bias,widths),pre),pv)
            att.forward=predict
            for name,y in states.items():
                kk,vv=[t.bfloat16() for t in histories[name]]
                y[sl].copy_(layer(y[sl].cuda(),position_ids=pos[:,T:],position_embeddings=suf))
            att.forward=orig
            del histories,kk,vv
        del layer,att,orig,chanunits,units
        g.log('exam',tag,i,torch.cuda.max_memory_allocated()/2**20)
    assert aa_cost==cap
    norm=k.weights(m);head=m.head();rows=[]
    for name,y in states.items():
        for j in range(0,len(ids),16):
            sl=slice(j,j+16)
            x=torch.stack([y[t,int(meta[t]['n'])-T-1] for t in range(j,j+16)])
            logits=k.final_logits(x.cuda(),m,norm,head)[:,opts].double().cpu()
            for rec,l in zip(meta[sl],logits):
                target=rec['target'];o=l.log_softmax(0)
                pick=int(l.argmax())
                others=torch.cat([l[:target],l[target+1:]])
                rows.append(dict(**rec,method=name,loss=float(-o[target]),pick=pick,correct=int(target==pick),
                    margin=float(l[target]-others.max()),logprob=' '.join(str(v) for v in o.tolist())))
    dest=root49/f'{tag}_choice49.csv'
    save(dest.with_suffix('.part'),rows);dest.with_suffix('.part').replace(dest)
    g.log('DONE',tag)
if __name__=='__main__':run49(*sys.argv[1].split('=',1))
