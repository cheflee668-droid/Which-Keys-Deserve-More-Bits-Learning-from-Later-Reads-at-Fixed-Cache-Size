"""Matched Qwen text decoder study. Evaluations consume the validation policy without refitting."""
import csv, sys, math, os, json, hashlib, gzip
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
import pyarrow.parquet as pq
from end_to_end import components,stages,fixed_orders,hard,score
from large_models import safe_open,AutoConfig,Qwen3_5DecoderLayer,Qwen3_5TextRotaryEmbedding,log
D=Path(__file__).resolve().parent
def corpus(name):
    path=D/'bench'/name
    digest=json.loads((path.parent/'bench_hashes.json').read_text())[name]
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
    if name.endswith('.parquet'):return pq.read_table(path).to_pylist()
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
def wiki(tok,split):
    text='\n\n'.join(pq.read_table(D/(split+'-00000-of-00001.parquet'),columns=['text'])['text'].to_pylist())
    ids=torch.tensor(tok.encode(text,add_special_tokens=False).ids)
    return ids[:ids.numel()//512*512].view(-1,512)
def fit_range(steps):
    # Equal distances in log2, covering the entire observed range of each KV head.
    x=torch.cat(steps).transpose(0,1).flatten(1).log2()
    return torch.stack([x.amin(1),x.amax(1)],1).float().cpu().tolist()
def quantize(w,bounds,bits):
    # A single unsigned index per key/head and two fixed log endpoints per layer/head.
    l,h=bounds.unbind(1)
    l=l[None,:,None,None]
    h=h[None,:,None,None]
    levels=2**bits-1
    scale=(h-l).clamp_min(1e-12)/levels
    idx=((w.log2()-l)/scale).round().clamp_(0,levels)
    return torch.exp2(l+idx*scale)
def rule(method,i,chosen):
    if method.startswith('only'):
        return 'flat' if int(method[4:])==i else 'full'
    if method.startswith('select'):
        return 'flat' if chosen==i else {'select':'full','select4':'log4','select8':'log8'}[method]
    return method
def evalscore(q,k,mode,bounds):
    if mode in ('log4','log8'):
        a,u=hard(q)
        b,w=hard(k)
        s=quantize(w,bounds,int(mode[-1]))
        return (a@b.transpose(-1,-2).unsqueeze(2))*u*(q.size(-1)**-.5)*s.transpose(-1,-2).unsqueeze(2)
    return score(q,k,mode)
class Weight:
    def __init__(self,model):
        self.model=model
        self.cfg=AutoConfig.from_pretrained(str(model),local_files_only=True,trust_remote_code=False).text_config
        self.cfg._attn_implementation='sdpa'
        self.idx=json.loads((model/'model.safetensors.index.json').read_text())['weight_map']
        self.cache={}
        self.root='model.language_model.'
    def param(self,key):
        shard=self.idx[key]
        if shard not in self.cache:self.cache[shard]=safe_open(str(self.model/shard),framework='pt',device='cpu')
        return self.cache[shard].get_tensor(key)
    def layer(self,i):
        with torch.device('meta'):l=Qwen3_5DecoderLayer(self.cfg,i)
        state={k:self.param(self.root+f'layers.{i}.'+k).to(device='cuda',dtype=torch.bfloat16) for k in l.state_dict()}
        l.load_state_dict(state,strict=True,assign=True)
        return l.eval()
    def head(self):
        name='lm_head.weight' if 'lm_head.weight' in self.idx else self.root+'embed_tokens.weight'
        return self.param(name).to('cuda',torch.bfloat16)
def save(name,rows):
    with open(D/(name+'.csv'),'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
def apply(o,x):
    # Hadamard gates on the hidden dimension.
    for order in o:
        from large_models import butterfly
        x=butterfly(x,order)
    return x
@torch.inference_mode()
def measure(w,ids,methods,policy,fit=False,items=None):
    cfg=w.cfg
    b=4
    T=ids.shape[1]
    e=w.param(w.root+'embed_tokens.weight')
    origin=e[ids].bfloat16()
    # Keep inactive paths in host RAM, so peak allocation does not grow with the grid.
    states={m:origin.clone() for m in methods}
    del origin
    pos=torch.arange(T,device='cuda')[None,:]
    rope=Qwen3_5TextRotaryEmbedding(cfg).cuda()
    cs=rope(torch.empty(1,device='cuda',dtype=torch.bfloat16),pos[None].expand(3,-1,-1))
    mask=torch.ones(T,T,device='cuda',dtype=torch.bool).triu(1)
    order=fixed_orders(cfg.head_dim,cfg.num_key_value_heads)['full']
    for i in range(cfg.num_hidden_layers):
        layer=w.layer(i)
        attn=getattr(layer,'self_attn',None)
        if attn is not None:
            old=attn.forward
            steps=[]
            def attention(hidden_states,position_embeddings,**kwargs):
                q,k,v,gate=components(attn,hidden_states,position_embeddings)
                a,h=(q,k) if kind=='reference' else stages(q,k,order)
                if fit and m=='full':steps.append(hard(h)[1])
                logits=evalscore(a,h,kind,bounds)
                prob=logits.masked_fill_(mask,-torch.inf).softmax(-1)
                y=(prob@v.unsqueeze(2)).flatten(1,2).transpose(1,2).to(hidden_states.dtype)
                return attn.o_proj((y*gate.sigmoid()).flatten(2)),None
            attn.forward=attention
        # Each one-site experiment agrees with full until its intervention.
        for m in methods:
            if m.startswith('only') and int(m[4:])>=i:continue
            kind=rule(m,i,policy.get('chosen'))
            bounds=None
            if attn is not None and kind in ('log4','log8'):
                bounds=torch.tensor(policy['ranges'][str(i)],device='cuda')
            state=states[m].cuda()
            for y in state.split(b):
                y.copy_(layer(y,position_ids=pos,position_embeddings=cs))
            states[m].copy_(state)
            del y,state
            if attn is not None and fit and m=='full':policy['ranges'][str(i)]=fit_range(steps)
        for m in methods:
            if m.startswith('only') and int(m[4:])==i:
                # The shared pre-layer state for this branch was saved at the previous iteration.
                kind='flat'
                state=states[m].cuda()
                for y in state.split(b):y.copy_(layer(y,position_ids=pos,position_embeddings=cs))
                states[m].copy_(state)
                del y,state
        for m in methods:
            if m.startswith('only') and int(m[4:])==i+1:states[m].copy_(states['full'])
        if attn is not None:
            attn.forward=old
            del attention,old
        del layer,attn
        if i%8==7:log('layer',i,'peak',torch.cuda.max_memory_allocated()//1048576)
    norm=1+w.param(w.root+'norm.weight').to('cuda').float()
    lm=w.head()
    out=[]
    for m,st in states.items():
        for j,z in enumerate(st.split(1)):
            x=z[0].cuda().float()
            if items is None:
                x=x[:-1]
                targets=ids[j,1:].cuda()
            else:
                item=items[j]
                x=x[item['at']].view(-1,x.shape[-1])
                targets=torch.tensor(item['targets'],device='cuda')
            x=(x*torch.rsqrt(x.square().mean(-1,keepdim=True)+cfg.rms_norm_eps)*norm).bfloat16()
            if items is not None and 'choices' in item:
                choice=torch.tensor(item['choices'],device='cuda')
                logits=F.linear(x,lm).float().index_select(-1,choice)
            else:
                logits=F.linear(x,lm).float()
            nll=F.cross_entropy(logits,targets,reduction='sum').item()
            correct=(logits.argmax(-1)==targets).sum().item()
            info=dict(method=m,idx=j,n=len(targets),loss=nll,hits=correct)
            if items is not None:
                info.update(dataset=item['dataset'],index=item['index'],exact=int(correct==len(targets)))
            out.append(info)
            del logits
        log(m,round(sum(r['loss'] for r in out[-len(ids):])/sum(r['n'] for r in out[-len(ids):]),6))
    return out
def calibrate(name,w,tok):
    x=wiki(tok,'validation')
    assert len(x)>=192
    pol={'ranges':{},'chosen':None}
    # Phase I fits only key-step ranges on 64 validation blocks.
    measure(w,x[:64],['full'],pol,fit=True)
    sites=[int(i) for i in pol['ranges']]
    # Phase II sees the next 128 validation blocks, disjoint from the fit.
    methods=['full']+['only'+str(i) for i in sites]+['log4','log8']
    rows=measure(w,x[64:192],methods,pol)
    save(name+'_valgrid',rows)
    d={m:np.array([r['loss']/r['n'] for r in rows if r['method']==m]) for m in methods}
    def delta(i):return d['only'+str(i)]-d['full']
    chosen=min(sites,key=lambda i:delta(i).mean())
    v=delta(chosen).reshape(-1,4).mean(1)
    # Sparse validation rule; the two-SE guard is a heuristic, not a test.
    if v.mean()+2*v.std(ddof=1)/math.sqrt(len(v))<0:pol['chosen']=chosen
    pol['input_sha256']=hashlib.sha256(x[:192].numpy().tobytes()).hexdigest()
    (D/(name+'_policy.json')).write_text(json.dumps(pol,indent=2))
    log(name,'frozen',pol['chosen'],v.mean(),v.std(ddof=1)/math.sqrt(len(v)))
if __name__=='__main__':
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.265)
    for arg in sys.argv[1:]:
        name,model=arg.split('=',1)
        tok=Tokenizer.from_file(str(Path(model)/'tokenizer.json'))
        log('start',name)
        calibrate(name,Weight(Path(model)),tok)
        torch.cuda.empty_cache()
