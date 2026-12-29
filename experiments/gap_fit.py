"""One positive FP16 multiplier per fixed INT4 key code, with no query-time fit."""
from pathlib import Path
import os,sys,csv,math,json,hashlib,gzip,time
import numpy as np
import torch
from torch.nn import functional as F
from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer,Qwen2RotaryEmbedding
from end_to_end import components,hard
from large_models import (safe_open,AutoConfig,Qwen3_5DecoderLayer,Qwen3_5TextRotaryEmbedding,
                          MistralDecoderLayer,MistralRotaryEmbedding,Tokenizer,pq,log)
D=Path(__file__).resolve().parent
torch.backends.cuda.matmul.allow_tf32=False
def f16(s):
    return s.clamp(2.**-24,65504.).half().float()
def mix(x,n):
    if n==0:return x
    x=x.contiguous()
    for i in range(n):
        l,r=x.view(-1,2,1<<i).unbind(1)
        x=(torch.stack((l+r,l-r),1)*math.sqrt(.5)).view_as(x)
    return x
def flatten(x):return x.transpose(0,1).flatten(1,-2)
def moment(q,k):
    # q [B,H,G,T,D], k [B,H,T,D]. Float q and rounded q appear jointly.
    y=flatten(q)
    a,t=hard(y)
    x=a*t
    b,s=hard(flatten(k))
    c=x.mT@x/x.size(1)
    cross=x.mT@y/x.size(1)
    u=(b*f16(s)).mean(1,keepdim=True)
    v=flatten(k).mean(1,keepdim=True)
    offset=u@c-v@cross.mT
    return c,cross,offset
def candidates(k,b,s,mom,which):
    out={'max':f16(s)}
    if 'ls' in which:out['ls']=f16((b*k).sum(-1,True)/b.square().sum(-1,True).clamp_min(1))
    if not set(which).difference(('max','ls')):return out
    c,cross,offset=mom
    den=((b@c)*b).sum(-1,True)
    def ratio(v):
        return f16(torch.where(den>0,v/den.clamp_min(1e-30),s))
    if 'self' in which:out['self']=ratio(((k@c)*b).sum(-1,True))
    num=k@cross.mT
    if 'raw' in which:out['raw']=ratio((b*num).sum(-1,True))
    if 'gap' in which:out['gap']=ratio((b*(num+offset)).sum(-1,True))
    return out
class Model:
    def __init__(self,path):
        self.path=Path(path)
        conf=AutoConfig.from_pretrained(path,local_files_only=True,trust_remote_code=False)
        kind=conf.model_type
        self.hybrid=kind=='qwen3_5'
        self.cfg=c=conf.text_config if self.hybrid else conf
        self.root='model.language_model.' if self.hybrid else 'model.'
        self.cfg._attn_implementation='sdpa'
        self.d=getattr(c,'head_dim',None) or c.hidden_size//c.num_attention_heads
        self.h=c.num_key_value_heads
        self.g=c.num_attention_heads//self.h
        self.depth=int(math.log2(self.d))
        self.Layer,Rot={'qwen3_5':(Qwen3_5DecoderLayer,Qwen3_5TextRotaryEmbedding),
          'mistral':(MistralDecoderLayer,MistralRotaryEmbedding),'qwen2':(Qwen2DecoderLayer,Qwen2RotaryEmbedding)}[kind]
        self.rope=Rot(c).cuda()
        self.idx=json.loads((self.path/'model.safetensors.index.json').read_text())['weight_map']
        self.cache={}
        self.tok=Tokenizer.from_file(str(self.path/'tokenizer.json'))
        log(kind,c.num_hidden_layers,self.h,self.g,self.d,getattr(c,'sliding_window',None))
    def param(self,key):
        p=self.idx[key]
        if p not in self.cache:self.cache[p]=safe_open(str(self.path/p),framework='pt',device='cpu')
        return self.cache[p].get_tensor(key)
    def layer(self,i):
        with torch.device('meta'):l=self.Layer(self.cfg,i)
        l.load_state_dict({k:self.param(self.root+f'layers.{i}.'+k).to(device='cuda',dtype=torch.bfloat16)
                         for k in l.state_dict()},strict=True,assign=True)
        return l.eval()
    def position(self,x):
        pos=torch.arange(x.size(1),device='cuda')[None]
        return pos,self.rope(x,pos[None].expand(3,-1,-1) if self.hybrid else pos)
    def head(self):
        return self.param('lm_head.weight' if 'lm_head.weight' in self.idx else self.root+'embed_tokens.weight').to('cuda',torch.bfloat16)
    def ids(self,ds,T,n,offset=0):
        if ds in ('test','validation'):
            text='\n\n'.join(pq.read_table(D/(ds+'-00000-of-00001.parquet'),columns=['text'])['text'].to_pylist())
        elif ds=='story':
            f=D/'Tiny1600.txt.gz'
            if not f.exists():
                sep='<|endoftext|>'
                src=(D/'data/TinyStories-valid.txt').read_text(encoding='utf8')
                f.write_bytes(gzip.compress(sep.join(src.split(sep)[:1600]).encode()))
            text='\n\n'.join(s.strip() for s in gzip.decompress(f.read_bytes()).decode().split('<|endoftext|>')[800:1600])
        elif ds=='worked':
            from scale_study import corpus
            text='\n\n'.join(p['question'].strip()+'\n'+p['answer'].strip() for p in corpus('gsm.parquet'))
        ids=torch.tensor(self.tok.encode(text,add_special_tokens=False).ids)
        log('stream',ds,len(ids),T,n,offset)
        x=ids[offset:offset+T*n].reshape(n,T)
        assert len(x)==n
        return x
def record(path,rows):
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def local(model,q,k,v,moms,lvl,cur):
    # Last eight causal rows of each length, recomputed on a common native trajectory.
    d=model.d
    cases=[]
    for end in (512,2048,4096,8192):
        cases.extend(range(end-8,end))
    idx=torch.tensor(cases,device='cuda')
    q=q.index_select(-2,idx)
    mask=torch.arange(k.size(2),device='cuda')[None,:]>idx[:,None]
    count=(idx+1).float()
    def sm(x):
        return F.log_softmax(x.masked_fill(mask,-torch.inf),-1)
    logits=(q@k.mT.unsqueeze(2))/math.sqrt(d)
    lp=sm(logits)
    p=lp.exp()
    ref=p@v.unsqueeze(2)
    def reduce(x):
        return x.reshape(len(q),-1,4,8).sum((1,3))
    energy=reduce(ref.square().sum(-1))
    top=lp.argmax(-1)
    data=[];key=[]
    for dep in (0,4,model.depth):
        x,y=mix(q,dep),mix(k,dep)
        a,t=hard(x);b,s=hard(y)
        intdot=(a@b.mT.unsqueeze(2))*(t/math.sqrt(d))
        steps=candidates(y,b,s,moms[dep],['max','ls','raw','self','gap'] if dep==model.depth else ['max','gap'])
        for m,u in steps.items():
            z=intdot*u.mT.unsqueeze(2)
            err=(z-logits).masked_fill(mask,0)
            mse=err.square().sum(-1)/count
            gap=(mse-(err.sum(-1)/count).square()).clamp_min(0)
            l=sm(z)
            ph=l.exp()
            new=ph@v.unsqueeze(2)
            kl=((lp-l).masked_fill(mask,0)*p).sum(-1)
            tv=.5*(p-ph).abs().sum(-1)
            data.append(torch.stack([reduce(gap),reduce(mse),reduce(kl),reduce(tv),
                reduce((ref-new).square().sum(-1)),energy,reduce((l.argmax(-1)!=top).float())],-1))
            key.append((dep,m))
    matrix=torch.stack(data).cpu().numpy()
    assert np.isfinite(matrix).all()
    for (dep,m),arr in zip(key,matrix):
        for j,block in enumerate(arr):
            for T,nums in zip((512,2048,4096,8192),block):
                cur.append(dict(layer=lvl,block=j,depth=dep,method=m,length=T,rows=model.h*model.g*8,
                       **dict(zip(['gap','mse','kl','tv','sse','energy','flips'],map(float,nums)))))
def fit(cal,layer,cs,model):
    qa=[];ka=[]
    for z in cal.split(2):
        q,k,_,_=components(layer.self_attn,layer.input_layernorm(z),cs)
        qa.append(q);ka.append(k)
    q,k=torch.cat(qa),torch.cat(ka)
    return {dep:moment(mix(q,dep),mix(k,dep)) for dep in [0,4,model.depth]}
@torch.inference_mode()
def run(name,path,n=12):
    model=Model(path)
    streams=['test','story','worked']
    calid=model.ids('validation',512,8)
    ids=torch.cat([model.ids(ds,8192,n) for ds in streams])
    hashes={'cal':hashlib.sha256(calid.numpy().tobytes()).hexdigest(),'test':hashlib.sha256(ids.numpy().tobytes()).hexdigest()}
    for f in ('config.json','tokenizer.json','model.safetensors.index.json'):hashes[f]=hashlib.sha256((model.path/f).read_bytes()).hexdigest()
    (D/(name+'_gap_inputs.json')).write_text(json.dumps(hashes,indent=2))
    e=model.param(model.root+'embed_tokens.weight')
    cal=e[calid].to('cuda',torch.bfloat16)
    seq=e[ids].bfloat16()
    pc,cc=model.position(cal)
    pt,ct=model.position(seq[:1].cuda())
    rows=[]
    store={}
    for i in range(model.cfg.num_hidden_layers):
        layer=model.layer(i)
        attn=getattr(layer,'self_attn',None)
        if attn is not None:
            moms=fit(cal,layer,cc,model)
            store[i]={a:tuple(x.cpu() for x in v) for a,v in moms.items()}
        for z in cal.split(2):z.copy_(layer(z,position_ids=pc,position_embeddings=cc))
        for j,host in enumerate(seq.split(1)):
            h=host.cuda()
            if attn is not None:
                q,k,v,_=components(attn,layer.input_layernorm(h),ct)
                part=[]
                local(model,q,k,v,moms,i,part)
                for r in part:r.update(block=j%n,corpus=streams[j//n])
                rows.extend(part)
                del q,k,v
            host.copy_(layer(h,position_ids=pt,position_embeddings=ct))
            del h
        if attn is not None:
            record(D/(name+'_gap_local.csv'),rows)
            del moms
        del layer,attn
        log(name,i,len(rows),'max MiB',torch.cuda.max_memory_allocated()//1048576)
    torch.save(store,D/(name+'_gap_bank.pt'))
    log('DONE',name,len(rows))
if __name__=='__main__':
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(float(os.getenv('CAP','.34')))
    name,path=sys.argv[1].split('=',1)
    run(name,path,int(sys.argv[2]) if len(sys.argv)>2 else 12)
