"""Layer-streamed multi-checkpoint replication, tested with torch 2.15 and transformers 5.26."""
import os
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
import csv,json,sys,time,math,gzip,hashlib
from pathlib import Path
import torch
from safetensors import safe_open
from tokenizers import Tokenizer
from transformers import AutoConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer,Qwen3_5TextRotaryEmbedding
from transformers.models.mistral.modeling_mistral import MistralDecoderLayer,MistralRotaryEmbedding
import pyarrow.parquet as pq
torch.backends.cuda.matmul.allow_tf32=False
torch.manual_seed(20261222)
D=Path(__file__).resolve().parent
M=7
start=time.time()
def log(*args):
    print(round(time.time()-start,1),*args,flush=True)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def blocks(model):
    tok=Tokenizer.from_file(str(model/'tokenizer.json'))
    path=D/'Tiny1600.txt.gz'
    if not path.exists():
        s='<|endoftext|>'
        source=(D/'data/TinyStories-valid.txt').read_text(encoding='utf8')
        path.write_bytes(gzip.compress(s.join(source.split(s)[:1600]).encode()))
    stories=gzip.decompress(path.read_bytes()).decode().split('<|endoftext|>')
    seen=set()
    rows=[]
    for doc in stories:
        ids=tuple(tok.encode(doc.strip(),add_special_tokens=False).ids)
        if len(ids)>128 and ids[:128] not in seen:
            seen.add(ids[:128])
            rows.append(ids[:128])
        if len(rows)==384:break
    assert len(rows)==384
    wiki=[]
    for split,n,key in [('validation',64,'204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c'),('test',128,'5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91')]:
        path=D/(split+'-00000-of-00001.parquet')
        assert digest(path)==key
        text='\n\n'.join(pq.read_table(path,columns=['text'])['text'].to_pylist())
        ids=tok.encode(text,add_special_tokens=False).ids
        assert len(ids)>=512*n
        wiki.extend(tuple(ids[j:j+512]) for j in range(0,n*512,512))
    assert len(set(wiki))==192
    return [('tiny',128,torch.tensor(rows)),('wiki',64,torch.tensor(wiki))]
def rotate(x,cs):
    u,v=cs
    r=u.size(-1)
    z=x[...,:r]
    a,b=z.chunk(2,-1)
    return torch.cat([z*u[:,None]+torch.cat([-b,a],-1)*v[:,None],x[...,r:]],-1)
def extract(layer,x,cs,nh,nk,d):
    a=layer.self_attn
    u=layer.input_layernorm(x)
    q=a.q_proj(u).view(len(x),x.size(1),nh,-1)
    gate=None
    if q.size(-1)==2*d:
        q,gate=q.chunk(2,-1)
        gate=gate[:,-1].sigmoid().float().flatten(1)

    k=a.k_proj(u).view(len(x),x.size(1),nk,d)
    v=a.v_proj(u).view(len(x),x.size(1),nk,d)
    if hasattr(a,'q_norm'):
        q=a.q_norm(q)
        k=a.k_norm(k)
    q=rotate(q.transpose(1,2),cs)[:,:,-1].reshape(len(x),nk,nh//nk,d)
    return q.float(),rotate(k.transpose(1,2),cs).float(),v.transpose(1,2).float(),gate
def butterfly(x,order):
    ix=order[None,:,None,:].expand_as(x)
    a,b=x.gather(-1,ix).chunk(2,-1)
    return torch.empty_like(x).scatter_(-1,ix,torch.cat([a+b,a-b],-1)*math.sqrt(.5))
def pool_cov(q,k,cal):
    # Fold two contiguous 128-coordinate blocks of each source head.
    def gram(t):
        z=t[:cal].reshape(-1,128)
        return (z.T@z)/len(z)
    return gram(q)+gram(k)
def fit_schedule(cov):
    layers=[]
    for i in range(4):
        l,r=cov.diag().argsort(stable=True).chunk(2)
        order=torch.cat([l,r.flip(0)])
        layers.append(order.tolist())
        B=butterfly(torch.eye(128,device='cuda')[None,None],order[None])[0,0]
        cov=B.T@cov@B
    (D/'schedule.json').write_text(json.dumps(layers))
def apply_schedule(q,k,cal,schedule):
    a,b=q[cal:],k[cal:]
    width=a.size(-1)
    for order in schedule:
        l,r=torch.tensor(order,device='cuda').chunk(2)
        if width==256:
            l,r=torch.cat([l,l+128]),torch.cat([r,r+128])
        index=torch.cat([l,r])[None,:].expand(a.size(1),-1)
        a,b=butterfly(a,index),butterfly(b,index)
    return a,b
def transforms(q,k,cal,schedule):
    yield 'identity',q[cal:],k[cal:]
    d=q.size(-1)
    def pair(x):
        x=x[cal:]
        n=64 if d==256 else d
        l,r=x[...,:n].chunk(2,-1)
        return torch.cat([(l+r)*math.sqrt(.5),(r-l)*math.sqrt(.5),x[...,n:]],-1)
    yield 'pair',pair(q),pair(k)
    if schedule is not None:
        yield 'transfer4',*apply_schedule(q,k,cal,schedule)
        for seed in range(5):
            gen=torch.Generator().manual_seed(6840+seed)
            random=[torch.randperm(128,generator=gen).tolist() for _ in range(4)]
            yield 'random'+str(seed),*apply_schedule(q,k,cal,random)
    for method in ('had','balance'):
        a,b=q,k
        for i in range(int(math.log2(d))):
            if method=='had':
                j=torch.arange(d,device='cuda')
                left=j[(j&(1<<i))==0]
                order=torch.cat([left,left+(1<<i)])[None,:].expand(q.size(1),-1)
            else:
                ms=a[:cal].square().mean((0,2))+b[:cal].square().mean((0,2))
                l,r=ms.argsort(dim=-1,stable=True).chunk(2,-1)
                order=torch.cat([l,r.flip(-1)],-1)
            a,b=butterfly(a,order),butterfly(b,order)
            yield method+str(i+1),a[cal:],b[cal:]
def metrics(q,k,v,cal,schedule):
    v=v[cal:]
    raw=q[cal:]@k[cal:].transpose(-1,-2)/math.sqrt(q.size(-1))
    ref=raw.softmax(-1)
    orig=ref@v
    top=raw.topk(2,dim=-1)
    valid=top.values[...,0]>top.values[...,1]
    ix=top.indices
    energy=orig.square().sum((1,2,3))
    def pairdiff(w):
        t=w.gather(-1,ix)
        return t[...,0]-t[...,1]
    for method,a,b in transforms(q,k,cal,schedule):
        err=(a@b.transpose(-1,-2)/math.sqrt(a.size(-1))-raw).abs().amax()
        modes=['ind','context','fp16'] if method in ('identity','balance4','had'+str(int(math.log2(q.size(-1))))) else ['ind']
        for mode in modes:
            da=a.abs().amax(-1,keepdim=True).clamp_min(1e-30)/M
            db=b.abs().amax(-1,keepdim=True).clamp_min(1e-30)/M
            if mode=='context':db=db.amax(-2,keepdim=True)
            ia,ib=(a/da).round(),(b/db).round()
            if mode=='fp16':da,db=da.half().float(),db.half().float()
            dot=ia@ib.transpose(-1,-2)
            scaled=dot*db.transpose(-1,-2)
            z=scaled*da/math.sqrt(a.size(-1))
            p=z.softmax(-1)
            dy=(p@v-orig).square().sum((1,2,3))
            kl=(ref*(raw.log_softmax(-1)-z.log_softmax(-1))).sum(-1).mean((1,2))
            change=(p.argmax(-1)!=ref.argmax(-1)).float().mean((1,2))
            ii,ff=pairdiff(dot),pairdiff(scaled)
            tie=(ii==0)&valid
            counts=[x.sum((1,2)) for x in (valid,tie,tie&(ff!=0),tie&(ff>0),(ii*ff<0)&valid)]
            arr=torch.stack([dy,energy,(raw-z).square().mean((1,2,3)),kl,change,*counts],dim=-1)
            assert torch.isfinite(arr).all()
            yield method,mode,err.item(),arr.cpu().tolist()
@torch.inference_mode()
def run(name,path):
    model=Path(path).expanduser()
    config=AutoConfig.from_pretrained(str(model),local_files_only=True,trust_remote_code=False)
    hybrid=config.model_type=='qwen3_5'
    if hybrid:config=config.text_config
    config._attn_implementation='sdpa'
    root='model.language_model.' if hybrid else 'model.'
    training=name=='q35_2b'
    schedule=None if training else json.loads((D/'schedule.json').read_text())
    cov=torch.zeros((128,128),device='cuda')

    typ=config.model_type
    Layer,RoPE=(Qwen3_5DecoderLayer,Qwen3_5TextRotaryEmbedding) if hybrid else (MistralDecoderLayer,MistralRotaryEmbedding)
    index=model/'model.safetensors.index.json'
    files=json.loads(index.read_text())['weight_map']
    H,K=config.num_attention_heads,config.num_key_value_heads
    d=config.head_dim
    assert (hybrid and d==256) or (typ=='mistral' and d==128)
    N=config.num_hidden_layers
    probes=[j for j in range(N) if config.layer_types[j]=='full_attention'] if hybrid else [0,7,15,23,31]
    log(name,typ,N,H,K,d,probes,'cuda',torch.cuda.get_device_name())
    items=blocks(model)
    cache={}
    def param(key):
        shard=files[key]
        if shard not in cache:cache[shard]=safe_open(str(model/shard),framework='pt',device='cpu')
        return cache[shard].get_tensor(key)
    emb=param(root+'embed_tokens.weight')
    rope=RoPE(config).cuda()
    streams=[]
    for corpus,cal,ids in items:
        x=emb[ids].to(device='cuda',dtype=torch.bfloat16)
        pos=torch.arange(x.size(1),device='cuda')[None]
        streams.append((corpus,cal,x,pos,rope(x,pos[None].expand(3,-1,-1) if hybrid else pos)))
    with open(D/f'{name}.csv','w',newline='') as f,open(D/f'{name}_checks.csv','w',newline='') as fc:
        out=csv.writer(f)
        out.writerow('model corpus layer doc method mode max_abs_logit_check sse energy logit_mse kl change valid ties resolved correct_ties reversals'.split())
        check=csv.writer(fc)
        check.writerow('model corpus layer heads kv_heads config_sha256 index_sha256 tokenizer_sha256 ids_sha256 rel_attn_error peak_mb'.split())
        hashes=[digest(model/p) for p in ['config.json','model.safetensors.index.json','tokenizer.json']]
        for i in range(N):
            with torch.device('meta'):layer=Layer(config,i)
            prefix=root+f'layers.{i}.'
            state={k:param(prefix+k).to(device='cuda',dtype=torch.bfloat16) for k in layer.state_dict()}
            layer.load_state_dict(state,strict=True,assign=True)
            layer.eval()
            for num,(corpus,cal,x,pos,cs) in enumerate(streams):
                qs,ks,vs,gates=[],[],[],[]
                saved=[]
                def capture(module,inp):
                    saved.append(inp[0][:,-1].float().clone())
                if i in probes:hook=layer.self_attn.o_proj.register_forward_pre_hook(capture)
                for a in range(0,len(x),max(1,4096//x.size(1))):
                    y=x[a:a+4096//x.size(1)]
                    if i in probes:
                        q,k,v,gate=extract(layer,y,cs,H,K,d)
                        if gate is not None:gates.append(gate)
                        qs.append(q)
                        ks.append(k)
                        vs.append(v)
                    y.copy_(layer(y,position_ids=pos,position_embeddings=cs))
                if i in probes:
                    hook.remove()
                    q,k,v=map(torch.cat,(qs,ks,vs))
                    del qs,ks,vs
                    target=torch.cat(saved)
                    ours=((q@k.transpose(-1,-2)/math.sqrt(d)).softmax(-1)@v).flatten(1)
                    if gates:ours=ours*torch.cat(gates)
                    if training and corpus=='tiny':cov+=pool_cov(q,k,cal)
                    rel=((target-ours).norm()/target.norm()).item()
                    log(name,i,corpus,'rel_attn',rel)
                    assert rel<.02
                    for method,mode,err,rows in metrics(q,k,v,cal,schedule):
                        out.writerows([[name,corpus,i,j,method,mode,err,*row] for j,row in enumerate(rows)])
                    ids_hash=hashlib.sha256(items[num][2].numpy().tobytes()).hexdigest()
                    check.writerow([name,corpus,i,H,K,*hashes,ids_hash,rel,torch.cuda.max_memory_allocated()//1048576])
                    f.flush()
                    fc.flush()
                    del q,k,v
            del layer,state
            if i%4==0:log('finished',i)
    if training:fit_schedule(cov/len(probes))
    log('DONE',name)
if __name__=='__main__':
    for item in sys.argv[1:]:
        name,path=item.split('=',1)
        torch.cuda.reset_peak_memory_stats()
        run(name,path)
        torch.cuda.empty_cache()
