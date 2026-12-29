"""Fixed, matched BABILong evaluation on unmodified qa2 and qa3 contexts."""
import os,sys,random,hashlib,json,csv,fcntl,gc
from pathlib import Path
import center24 as ct
from center24 import g,k,e,t,read,torch
from model21 import Standard,components
from mp_short import enc
from torch.nn import functional as F
ROOMS=['bathroom','bedroom','garden','hallway','kitchen','office']
sha=lambda s:hashlib.sha256(s.encode()).hexdigest()
def prepare(m,task,n,upto):
    src=Path(os.environ.get('BABI_ROOT','babilong12'))
    name=f'qa{task}_{n}k.json'
    fp=src/name
    dig=hashlib.sha256(fp.read_bytes()).hexdigest()
    cases=json.loads(fp.read_text(encoding='utf-8'))
    order=list(range(100));random.Random(2525+task).shuffle(order)
    assert len(cases)==100
    for j in order[int(os.environ.get("SKIP28","0")):upto]:
        x=cases[j];q=x['question'].strip()
        obj=q.split()[3]
        prefix='The '+obj[:-1]+' is in the' if task==2 else 'Before the '+q.split()[-1][:-1]+', the '+obj+' was in the'
        text=('Track the movements of people and objects in the following passage. Ignore unrelated text. '
              'An object travels with the person carrying it. When it is put down it stays in that room until picked up again. '
              'Use only the events in the passage to answer the question. Give the room name.\n\n'
              '<context>\n'+x['input'].strip()+'\n</context>\n\nQuestion: '+q)
        s='<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\n'+text+'<|im_end|>\n<|im_start|>assistant\n'+prefix
        seq=enc(m.tok,s)
        assert len(seq)<m.cfg.max_position_embeddings
        yield torch.tensor([seq]),dict(task=task,item=j,length=n,n=len(seq),gold=ROOMS.index(x['target'].strip()),digest=sha(str(seq)),source=dig)
@torch.inference_mode()
def run(tag,path,n,count,which):
    g.settings()
    ct.TAG=tag;m=Standard(path);H=k.matrix(m)
    ct.centers=torch.load(g.D/(tag+'_static24.pt'),map_location='cpu',weights_only=True).cuda().float()
    import origin25 as origins
    static=torch.load(g.D/(tag+'_const25.pt'),map_location='cpu',weights_only=True).float().cuda()
    choices=ct.extended(read(g.D/(tag+'_cal21.csv')))
    tokens=[enc(m.tok,' '+s) for s in ROOMS]
    assert all(len(x)==1 for x in tokens)
    tid=[x[0] for x in tokens]
    E=m.param(m.root+'embed_tokens.weight')
    source=[v for j in (2,3) for v in prepare(m,j,n,count)]
    # Concurrent workers may execute disjoint combinations.
    for name in which:
        outfile=g.D/f'{tag}_babi28_{n}_{name}.csv'
        if outfile.exists():continue
        with outfile.with_suffix('.lock').open('a') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            if outfile.exists():continue
            g.log('begin',n,name,len(source))
            states=[E[ids].bfloat16() for ids,_ in source]
            size=max(a.shape[1] for a,_ in source)
            pos,cs=m.position(torch.zeros((1,size,1),device='cuda',dtype=torch.bfloat16))
            for i in range(m.cfg.num_hidden_layers):
                layer=m.layer(i);att=layer.self_attn
                native=att.forward;config=[ct.configure(choices.get(name,choices['tr']),i,s,m.h) for s in 'kv']
                def attn(hidden_states,position_embeddings,**kw):
                    q,K,V,_=components(att,hidden_states,position_embeddings)
                    end=(K.shape[2]-1)//64*64
                    x,y=[ct.decode(j[:,:,:end],p,H).bfloat16() for j,p in zip((K,V),config)]
                    if name=='pro':
                        pk=origins.prekeys(att,hidden_states)
                        mu=pk[:,:,:8192].mean(2,keepdim=True).bfloat16().float()
                        sub=tuple(z[:,:end] for z in position_embeddings)
                        x=origins.rotate((origins.quant(pk[:,:,:end]-mu,'end')+mu).bfloat16(),sub).bfloat16()
                    if name in ('bias','preB','preC'):
                        pk=origins.prekeys(att,hidden_states)[:,:,:end] if name!='bias' else None
                        x=origins.origin(name,K[:,:,:end],pk,position_embeddings,static[i]).bfloat16()
                    y=t.longatt(q.flatten(1,2).bfloat16(),K.bfloat16(),V.bfloat16(),x,y)
                    return att.o_proj(y.transpose(1,2).flatten(2)),None
                att.forward=attn
                for st in states:
                    L=st.shape[1]
                    st.copy_(layer(st.cuda(),position_ids=pos[:,:L],position_embeddings=tuple(s[:,:L] for s in cs)))
                att.forward=native
                del layer,att,native,attn
                if i%7==0:g.log(name,n,i,torch.cuda.max_memory_allocated()//1048576)
            out=torch.cat([st[:,-1] for st in states]).cuda()
            head=m.head();norm=k.weights(m)
            logits=k.final_logits(out,m,norm,head).cpu().double()
            rows=[]
            for (_,data),scores in zip(source,logits):
                a=scores[tid];w=a-a.max()
                rows.append(dict(**data,method=name,match=int(a.argmax().item()==data['gold']),greedy=int(scores.argmax().item()==tid[data['gold']]),loss=float(-w.log_softmax(-1)[data['gold']]),**dict(zip(ROOMS,w.tolist()))))
            tmp=outfile.with_suffix('.tmp')
            k.record(tmp,rows);tmp.replace(outfile)
            g.log('saved',outfile.name,sum(a['match'] for a in rows),sum(a['greedy'] for a in rows))
            del states,head,logits;gc.collect();torch.cuda.empty_cache()
    g.log('DONE',tag,n)
if __name__=='__main__':run(*sys.argv[1].split('=',1),int(sys.argv[2]),int(sys.argv[3]),sys.argv[4:])