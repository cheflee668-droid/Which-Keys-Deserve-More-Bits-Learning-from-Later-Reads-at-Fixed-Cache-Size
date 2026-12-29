"""Paired greedy AIME 2024/25/26 with fixed precision masks, 1024-token response cap."""
from selective import *
from bench_eval import problem_sets,chat,enc
from solve_math import extract
from transformers.cache_utils import DynamicCache
def problem(mdl,question):
    txt='Solve this problem. Show concise working in at most 800 tokens. End with the final integer alone in \\boxed{}. Do not put units inside the box.\n'+question
    return enc(mdl.tok,chat(txt)) if mdl.hybrid else [1,3]+enc(mdl.tok,txt)+[4]
def weights(mdl):
    n=mdl.param(mdl.root+'norm.weight').to('cuda').float()
    if mdl.hybrid:n+=1
    return n
def matrix(m):
    return mix(torch.eye(m.d,device='cuda'),m.depth)
def makeqk(q,k,high,H,fp=None):
    # Same arithmetic for each mask. Simulate storage before BF16 SDPA.
    a,t=hard(q@H)
    y=k@H
    b,s=hard(y)
    qr=a*t;kr=torch.where(high,y,b*f16(s))
    if fp is not None:
        qr=torch.where(fp.unsqueeze(-1),q,qr)
        kr=torch.where(fp,k,kr)
    return qr.bfloat16(),kr.bfloat16()
def final_logits(x,mdl,norm,head):
    x=x.float()
    y=x*torch.rsqrt(x.square().mean(-1,keepdim=True)+mdl.cfg.rms_norm_eps)*norm
    return F.linear(y.bfloat16(),head).float()
class Inference:
    def __init__(self,m,plan):
        self.m=m;self.plan=plan
        self.H=matrix(m)
        self.norm=weights(m)
        self.head=m.head()
        self.emb=self.head if 'lm_head.weight' not in m.idx else m.param(m.root+'embed_tokens.weight').to('cuda',torch.bfloat16)
        self.split=int(os.getenv('MP_START','0'))
        self.layers=[]
        for i in range(m.cfg.num_hidden_layers):
            with torch.cuda.device(1 if i<self.split else 0):
                self.layers.append(m.layer(i))
        self.Hs=[self.H,self.H.to('cuda:1')] if self.split else [self.H]
        self.audit=None
        for i in plan:
            att=self.layers[i].self_attn
            att.forward=self.wrap(i,att)
    def reset(self,paths,ids,limit):
        self.kv={}
        self.cache=DynamicCache(config=self.m.cfg) if self.m.hybrid else None
        self.cap=ids.size(1)+limit;self.n=0
        self.valid=F.pad(ids!=-1,(0,limit),value=True)
        self.full=torch.tensor([p=='ref' for p in paths],device='cuda')[:,None,None,None]
        self.hi={i:torch.stack([self.plan[i].get(p,self.plan[i]['max']) for p in paths])[:,:,None,None].to('cuda:1' if i<self.split else 'cuda:0') for i in self.plan}
        self.fulls=[self.full,self.full.to('cuda:1')] if self.split else [self.full]
    def wrap(self,i,att):
        def inner(hidden_states,position_embeddings,**kw):
            q,k,v,g=components(att,hidden_states,position_embeddings)
            if getattr(self,'with_joint',False):
                q,k=self.compare(i,q,k)
            else:
                q,k=makeqk(q,k,self.hi[i],self.Hs[k.device.index],self.fulls[k.device.index])
            v=v.bfloat16()
            B,K,L,D=k.shape
            end=self.n+L
            if self.n==0:
                self.kv[i]=torch.empty((2,B,K,self.cap,D),device=k.device,dtype=k.dtype)
            kk,vv=self.kv[i].unbind(0)
            kk[:,:,self.n:end]=k
            vv[:,:,self.n:end]=v
            # Split the prefill to keep temporary probability tensors small.
            def attend(a,b):
                window=self.keep if L==1 else self.keep[:,:,a:b,:]
                if L==1:
                    # At a single decode position every head sees the same causal prefix.
                    # Fold query groups into rows to avoid expanding cached K and V.
                    data=F.scaled_dot_product_attention(q.squeeze(-2),kk[:,:,:end],vv[:,:,:end],attn_mask=window)
                    return data.flatten(1,2).unsqueeze(1)
                data=F.scaled_dot_product_attention(q.flatten(1,2)[:,:,a:b],kk[:,:,:end],vv[:,:,:end],
                                             attn_mask=window,enable_gqa=True)
                return data.transpose(1,2)
            y=attend(0,L) if L<=96 else torch.cat([attend(a,min(L,a+96)) for a in range(0,L,96)],1)
            if self.audit is not None:
                # Check the entire cached prefix, on identical projected inputs.
                self.audit.setdefault(i,[]).append((k.clone(),v.clone()))
                if L==1:
                    fullk,fullv=[torch.cat([p[j] for p in self.audit[i]],2) for j in [0,1]]
                    assert torch.equal(kk[:,:,:end],fullk) and torch.equal(vv[:,:,:end],fullv)
                    z=(q.float()@fullk.float().mT.unsqueeze(2))/math.sqrt(D)
                    alt=(torch.softmax(z,-1)@fullv.float().unsqueeze(2)).flatten(1,2).transpose(1,2)
                    err=float(torch.norm(y.float()-alt)/torch.norm(alt))
                    self.maxerr=max(self.maxerr,err)
                    assert err<.015,(i,err)
            if g is not None:y=y*g.sigmoid()
            return att.o_proj(y.flatten(2)),None
        return inner
    def step(self,ids):
        B,L=ids.shape
        hidden=F.embedding(ids.clamp_min(0),self.emb)
        valid=self.valid[:,:self.n+L]
        pos=valid.long().cumsum(1)[:,self.n:].sub(1).clamp_min(0)
        cs=self.m.rope(hidden,pos[None].expand(3,-1,-1) if self.m.hybrid else pos)
        self.keep=valid[:,None,None,:]
        if L>1:
            self.keep=(self.keep&torch.ones(L,L,device='cuda',dtype=torch.bool).tril())|torch.eye(L,device='cuda',dtype=torch.bool)
        info=self.keep
        for dev,lo,hi in [(1,0,self.split),(0,self.split,len(self.layers))]:
            if lo>=hi:continue
            with torch.cuda.device(dev):
                self.keep=info.to(dev)
                hidden=hidden.to(dev)
                cp=pos.to(dev);co=tuple(x.to(dev) for x in cs)
                pad=valid.long().to(dev) if L>1 else None
                for i in range(lo,hi):
                    mask=pad if i not in self.plan else None
                    hidden=self.layers[i](hidden,position_ids=cp,position_embeddings=co,attention_mask=mask,cache=self.cache,use_cache=self.m.hybrid)
        self.n+=L
        return final_logits(hidden[:,-1],self.m,self.norm,self.head)
    def check(self):
        paths=['max','mean','robust','gain','ref']
        a=torch.tensor([[51,72,241,103,464,58,981,27,11,99,143,957,32,83,626,98]]*len(paths),device='cuda')
        self.reset(paths,a,0);u=self.step(a)
        self.audit={};self.maxerr=0
        self.reset(paths,a,0);self.step(a[:,:15]);z=self.step(a[:,15:])
        assert len(self.audit)==len(self.plan)
        log('matched prefix',len(self.audit),'worst relative attention error',self.maxerr)
        self.audit=None
        self.reset(paths,F.pad(a,(4,0),value=-1),0);pad=self.step(F.pad(a,(4,0),value=-1))
        for label,x in [('cache',z),('pad',pad)]:
            sim=F.cosine_similarity(u,x)
            log(label,'self-check',sim.tolist())
            assert torch.isfinite(sim).all() and sim[-1]>.95
        # Replaying identical cache boundaries must reproduce identical predictions.
        self.reset(paths,a,0);self.step(a[:,:15]);again=self.step(a[:,15:])
        assert torch.equal(z.argmax(-1),again.argmax(-1))
        self.kv={}
    def generate(self,tasks,paths,limit):
        ids0=[problem(self.m,p[2]) for p in tasks for m in paths]
        T=max(map(len,ids0))
        ids=torch.tensor([[-1]*(T-len(x))+x for x in ids0],device='cuda')
        self.reset(paths*len(tasks),ids,limit)
        out=[]
        done=torch.zeros(len(ids0),device='cuda',dtype=torch.bool)
        stop=(248046,248044) if self.m.hybrid else (2,2)
        for j in range(limit):
            ids=self.step(ids).argmax(-1,keepdim=True)
            out.append(ids)
            done|=(ids[:,0]==stop[0])|(ids[:,0]==stop[1])
            if j%256==255:log('tokens',j+1,int(done.sum()),len(ids0),torch.cuda.max_memory_allocated()//1048576)
            if j%16==15 and done.all():break
        data=[]
        for i,x in enumerate(torch.cat(out,1).tolist()):
            n=next((j for j,t in enumerate(x) if t in stop),len(x))
            raw=self.m.tok.decode(x[:n],skip_special_tokens=False)
            pred=extract(raw)
            ds,idx,_,gold=tasks[i//len(paths)]
            data.append(dict(dataset=ds,index=idx,method=paths[i%len(paths)],tokens=n,stopped=int(n<len(x)),parsed=int(bool(pred)),gold=gold,pred=pred,correct=int(pred==gold),sha256=hashlib.sha256(raw.encode()).hexdigest()))
        self.kv={}
        return data
@torch.inference_mode()
def run(name,path,batch,part=0,parts=1,methods='max,mean,gain,robust,ref',limit=1024):
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(float(os.getenv('CAP','.958')))
    if int(os.getenv('MP_START','0')):torch.cuda.set_per_process_memory_fraction(float(os.getenv('CAP2','.3')),1)
    m=Model(path)
    plan=masks(name)
    model=Inference(m,plan)
    model.check()
    ps=methods.split(',')
    tasks=sorted(problem_sets()[:90],key=lambda a:len(problem(m,a[2])))[part::parts]
    stem=name+'_mp_aime_'+str(part)+'of'+str(parts)+'_'+str(limit)+'_'+methods.replace(',','-')
    filename=D/(stem+'.csv')
    results=[]
    if filename.exists():
        with filename.open() as f:results=list(csv.DictReader(f))
        assert [(r['dataset'],int(r['index']),r['method']) for r in results]==[(d,i,j) for d,i,_,_ in tasks for j in ps][:len(results)]
    while len(results)<len(tasks)*len(ps):
        j=len(results)//len(ps)
        # Optional replay of the successful batch sizes on the original GPU runs.
        if os.getenv('REPLAY_BATCH')=='1':
            assert part==0 and parts==1 and limit==1024
            sizes={'q2':[(0,16)],'q9':[(0,6),(12,5),(62,4),(82,3)],
                   'mis':[(0,5),(45,4),(69,3),(84,2),(88,1)]}
            batch=[size for start,size in sizes[name] if start<=j][-1]
        take=min(len(tasks)-j,batch)
        log('batch',j,take,'max prompt',len(problem(m,tasks[j+take-1][2])))
        try:rows=model.generate(tasks[j:j+take],ps,limit)
        except torch.cuda.OutOfMemoryError:
            if take<=1 or os.getenv('REPLAY_BATCH')=='1':raise
            batch=take-1
            model.kv={};model.cache=None
            torch.cuda.empty_cache()
            log('retry with batch',batch)
            continue
        results.extend(rows)
        record(filename,results)
        log('saved',name,len(results))
    log('DONE aime',name,len(results))
if __name__=='__main__':run(*sys.argv[1].split('=',1),int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),sys.argv[5],int(sys.argv[6]))
