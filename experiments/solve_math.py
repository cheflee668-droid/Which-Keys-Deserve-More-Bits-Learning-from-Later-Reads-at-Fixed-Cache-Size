"""Greedy generation with a causal INT4 key cache and the checkpoints' native linear layers."""
import re
from bench_eval import *
from transformers.cache_utils import DynamicCache
def prompt(question):
    return chat('Solve this problem. Show concise working in at most 400 tokens. End with the final integer alone in \\boxed{}. Do not put units inside the box.\n'+question)
def extract(t):
    # A complete boxed number must be present. Missing answers and truncated boxes fail.
    boxes=re.findall(r'\\boxed\s*\{([^{}]*)\}',t)
    if not boxes:return ''
    x=boxes[-1].strip().replace(',','').replace(' ','').replace('\\,','').replace('$','').strip()
    if not re.fullmatch(r'[+-]?[0-9]+(?:\.0+)?',x):return ''
    return str(int(x.split('.')[0]))
class Decoder:
    def __init__(self,w,policy):
        self.cfg=w.cfg
        self.chunk=0
        self.pol=policy
        self.layers=[w.layer(i) for i in range(self.cfg.num_hidden_layers)]
        self.norm=1+w.param(w.root+'norm.weight').cuda().float()
        self.head=w.head()
        self.emb=self.head if 'lm_head.weight' not in w.idx else w.param(w.root+'embed_tokens.weight').to('cuda',torch.bfloat16)
        self.rope=Qwen3_5TextRotaryEmbedding(w.cfg).cuda()
        d=w.cfg.head_dim
        self.H=apply(fixed_orders(d,1)['full'],torch.eye(d,device='cuda')[None,None])[0,0].contiguous()
        self.kv={}
        self.native={}
        self.audit=None
        self.bounds={int(k):torch.tensor(v,device='cuda') for k,v in policy['ranges'].items()}
        for i,l in enumerate(self.layers):
            a=getattr(l,'self_attn',None)
            if a is not None:
                self.native[i]=a.forward
                a.forward=self.wrap(a,i)
    def reset(self,methods,mask,limit):
        self.cache=DynamicCache(config=self.cfg)
        self.kv={}
        self.n=0
        self.methods=methods
        self.mask=mask
        self.cap=limit
        self.flat={}
        self.bits={}
        for i in self.bounds:
            rs=[rule(m,i,self.pol['chosen']) for m in methods]
            assert all(r in ('full','flat','log4','log8') for r in rs)
            self.flat[i]=torch.tensor([r=='flat' for r in rs],device='cuda')[:,None,None,None,None] if 'flat' in rs else None
            self.bits[i]=torch.tensor([r in ('log4','log8') for r in rs],device='cuda')[:,None,None,None] if any(r.startswith('log') for r in rs) else None
    def wrap(self,att,i):
        def f(hidden_states,position_embeddings,**kw):
            q,k,v,gate=components(att,hidden_states,position_embeddings)
            if self.audit is not None:
                self.audit.setdefault(i,[]).append((q,k,v))
            a,u=hard(q@self.H)
            b,s=hard(k@self.H)
            B,K,L,D=b.shape
            start,end=self.n,self.n+L
            if start==0:
                self.kv[i]=(torch.empty(B,K,self.cap,D,dtype=torch.int8,device='cuda'),
                    torch.empty(B,K,self.cap,D,dtype=torch.bfloat16,device='cuda'),
                    torch.empty(B,K,self.cap,1,dtype=torch.float32,device='cuda'))
            ki,va,sc=self.kv[i]
            if self.bits[i] is not None:
                s=torch.where(self.bits[i],quantize(s,self.bounds[i],4),s)
            ki[:,:,start:end]=b
            va[:,:,start:end]=v
            sc[:,:,start:end]=s
            w=sc[:,:,:end]
            coeff=w.transpose(-1,-2).unsqueeze(2)
            mean=None
            if self.flat[i] is not None:
                valid=self.mask[:,:end].float()[:,None,:,None]
                mean=(w*valid).cumsum(-2)[:,:,start:end]/valid.cumsum(-2)[:,:,start:end].clamp_min(1)
            def rows(lo,hi):
                dots=(a[:,:,:,lo:hi]@ki[:,:,:end].float().transpose(-1,-2).unsqueeze(2))*u[:,:,:,lo:hi]*(D**-.5)
                mult=coeff if mean is None else torch.where(self.flat[i],mean[:,:,lo:hi].unsqueeze(2),coeff)
                logits=(dots*mult).masked_fill_(~self.keep[:,:,:,lo:hi],-torch.inf)
                return (logits.softmax(-1)@va[:,:,:end].float().unsqueeze(2)).flatten(1,2).transpose(1,2)
            chunk=self.chunk or L
            y=rows(0,L) if L<=chunk else torch.cat([rows(j,j+chunk) for j in range(0,L,chunk)],1)
            if self.audit is not None and start and self.keep.all():
                # Recompute the last attention row without storing integer K codes, using
                # the identical projected BF16 input trajectory to isolate cache logic.
                raw_k=torch.cat([p[1] for p in self.audit[i]],2)
                raw_v=torch.cat([p[2] for p in self.audit[i]],2)
                # Preserve GEMM row counts for the exact bitwise cache check.
                ka,step=hard(torch.cat([p[1]@self.H for p in self.audit[i]],dim=2))
                assert torch.equal(ki[:,:,:end].float(),ka)
                assert torch.equal(va[:,:,:end].float(),raw_v)
                assert torch.equal(w,step)
                refcodes,refsteps=hard(raw_k@self.H)
                assert torch.equal(ka,refcodes)
                torch.testing.assert_close(step,refsteps,rtol=2e-6,atol=2e-7)
                check=[]
                for j,method in enumerate(self.methods):
                    s=step[j:j+1]
                    if rule(method,i,self.pol['chosen'])=='flat':s=s.mean(-2,keepdim=True).expand_as(s)
                    deq=ka[j:j+1]*s
                    alt=((a[j:j+1]*u[j:j+1])@deq.transpose(-1,-2).unsqueeze(2))*(D**-.5)
                    check.append(alt.softmax(-1)@raw_v[j:j+1].unsqueeze(2))
                ref=torch.cat(check).flatten(1,2).transpose(1,2)
                self.maxerr=max(self.maxerr,(y-ref).abs().max().item())
                torch.testing.assert_close(y,ref,rtol=1e-4,atol=1e-4)
            y=y.to(hidden_states.dtype)*gate.sigmoid()
            return att.o_proj(y.flatten(2)),None
        return f
    def step(self,x):
        B,L=x.shape
        h=F.embedding(x,self.emb)
        valid=self.mask[:,:self.n+L]
        pos=valid.long().cumsum(-1)[:,self.n:].sub(1).clamp_min(0)
        cs=self.rope(h,pos[None].expand(3,-1,-1))
        self.keep=valid[:,None,None,None,:]
        if L>1:
            lower=torch.ones(L,L,device=x.device,dtype=torch.bool).tril()
            # Padded query rows attend to themselves only. Valid rows never read padding.
            self.keep=(self.keep&lower)|torch.eye(L,device=x.device,dtype=torch.bool)
        for l in self.layers:
            mask=valid.long() if L>1 and not hasattr(l,'self_attn') else None
            h=l(h,cache=self.cache,position_ids=pos,position_embeddings=cs,attention_mask=mask,use_cache=True)
        self.n+=L
        x=h[:,-1].float()
        y=(x*torch.rsqrt(x.square().mean(-1,keepdim=True)+self.cfg.rms_norm_eps)*self.norm).bfloat16()
        return F.linear(y,self.head).float()
    def check(self):
        x=torch.tensor([[178,91,334,448,102,55,41,302,186,55,111,83,21,72,54,33]]*2,device='cuda')
        mask=torch.ones_like(x,dtype=torch.bool)
        ms=['full','only3']
        self.reset(ms,mask,16)
        ref=self.step(x)
        self.reset(ms,mask,16)
        self.audit={}
        self.maxerr=0.
        self.step(x[:,:15])
        inc=self.step(x[:,15:])
        assert len(self.audit)==len(self.bounds)
        self.audit=None
        sim=F.cosine_similarity(ref,inc).min().item()
        log('cache self-check',sim,'same-input max error',self.maxerr,'peak',torch.cuda.max_memory_allocated()//1048576)
        assert torch.isfinite(inc).all()
        short=x[:,:12]; pad=F.pad(short,(4,0),value=248044)
        self.reset(ms,mask[:,:12],12)
        plain=self.step(short)
        self.reset(ms,pad!=248044,16)
        padded=self.step(pad)
        cp=F.cosine_similarity(plain,padded).min().item()
        log('padding self-check',cp)
        assert torch.isfinite(padded).all()
        for i,a in self.native.items():self.layers[i].self_attn.forward=a
        self.reset(ms,mask,16)
        u=self.step(x)
        self.reset(ms,mask,16)
        self.step(x[:,:15])
        v=self.step(x[:,15:])
        log('native cache cosine',F.cosine_similarity(u,v).min().item())
        assert torch.isfinite(v).all()
        for i in self.native:
            a=self.layers[i].self_attn
            a.forward=self.wrap(a,i)
    def generate(self,problems,methods,limit,tok):
        inputs=[enc(tok,prompt(x[2])) for x in problems for m in methods]
        size=max(map(len,inputs))
        ids=torch.tensor([[248044]*(size-len(x))+x for x in inputs],device='cuda')
        cap=size+limit
        mask=F.pad(ids!=248044,(0,limit),value=True)
        self.reset(methods*len(problems),mask,cap)
        ret=[]
        done=torch.zeros(len(inputs),dtype=torch.bool,device='cuda')
        for j in range(limit):
            logits=self.step(ids)
            ids=logits.argmax(-1,keepdim=True)
            ret.append(ids)
            done|=(ids[:,0]==248046)|(ids[:,0]==248044)
            if j%128==127:log('generating',j+1,int(done.sum()),len(inputs),'peak',torch.cuda.max_memory_allocated()//1048576)
            if j%8==7 and done.all():break
        rows=[]
        for i,raw in enumerate(torch.cat(ret,-1).tolist()):
            stop=next((u for u,t in enumerate(raw) if t in (248044,248046)),len(raw))
            complete=stop<len(raw)
            ids=raw[:stop]
            dec=tok.decode(ids,skip_special_tokens=False)
            pred=extract(dec)
            ds,index,question,answer=problems[i//len(methods)]
            rows.append(dict(dataset=ds,index=index,method=methods[i%len(methods)],tokens=len(ids),
                stopped=int(complete),parsed=int(bool(pred)),gold=answer,pred=pred,correct=int(pred==answer),
                completion_sha256=hashlib.sha256(dec.encode()).hexdigest()))
        return rows
@torch.inference_mode()
def main():
    name,path=sys.argv[1].split('=')
    data=sys.argv[2]
    batch=int(sys.argv[3])
    methods=sys.argv[4].split(',')
    limit=int(sys.argv[5])
    shard,parts=(map(int,sys.argv[6:8]) if len(sys.argv)>6 else (0,1))
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get('CAP','.947')))
    model=Path(path)
    tok=Tokenizer.from_file(str(model/'tokenizer.json'))
    assert enc(tok,'<|im_end|>')==[248046] and enc(tok,'<|endoftext|>')==[248044]
    pol=json.loads((D/(name+'_policy.json')).read_text())
    tasks=problem_sets()
    if data=='aime':tasks=tasks[:90]
    elif data=='gsm':
        subset=set(np.random.default_rng(6184).choice(1319,192,replace=False).tolist())
        tasks=[x for x in tasks if x[0]=='gsm' and x[1] in subset]
    elif data=='mathint':
        tasks=[x for x in tasks if x[0]=='math500' and x[3].isdigit() and str(int(x[3]))==x[3]]
    else:raise ValueError(data)
    tasks=sorted(tasks,key=lambda x:len(enc(tok,prompt(x[2]))))[shard::parts]
    log('init',name,data,batch,methods,len(tasks),limit)
    dec=Decoder(Weight(model),pol)
    dec.chunk=int(os.environ.get('PREFILL_CHUNK','0'))
    dec.check()
    label=name+'_solve_'+data+('_t'+str(limit) if data=='aime' and limit!=1024 else '')+('_'+str(shard)+'of'+str(parts) if parts>1 else '')
    results=[]
    if (D/(label+'.csv')).exists():
        with open(D/(label+'.csv')) as f:results=list(csv.DictReader(f))
        assert [(r['dataset'],int(r['index']),r['method']) for r in results]==[(d,i,m) for d,i,q,a in tasks for m in methods][:len(results)]
    while len(results)<len(tasks)*len(methods):
        start=len(results)//len(methods)
        if os.environ.get('ARCHIVE_BATCHES')=='1' and data=='aime' and name=='q9' and parts==1:
            if limit==1024:
                batch=15 if start<75 else 7
                dec.chunk=0
            if limit==2048:
                batch=12 if start<24 else 11
                dec.chunk=0 if start<24 else 64
        assert batch>0
        cur=tasks[start:start+batch]
        log('batch',start,len(cur))
        results.extend(dec.generate(cur,methods,limit,tok))
        save(label,results)
        log('saved',len(results),sum(int(x['parsed']) for x in results))
    log('DONE',name,data)
if __name__=='__main__':main()
