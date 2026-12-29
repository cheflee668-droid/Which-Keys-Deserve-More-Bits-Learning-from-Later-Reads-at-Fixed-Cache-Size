"""Stream the reference and all Q/K intervention paths together, one decoder layer at a time."""
import csv, sys, math, json, time, hashlib
from pathlib import Path
import torch
import torch.nn.functional as F
from large_models import (blocks, rotate, butterfly, safe_open, AutoConfig, Qwen3_5DecoderLayer,
                          Qwen3_5TextRotaryEmbedding, MistralDecoderLayer, MistralRotaryEmbedding,log)
D=Path(__file__).resolve().parent
B=64
T=512
batch=4
methods=['native','reference','identity','had2','had4','full','transfer','local','fp16','p4','half','flat','keyonly']
def components(mod,x,cs):
    d=mod.head_dim
    bh=(len(x),x.size(1),-1,d)
    gate=None
    if hasattr(mod,'q_norm'):
        q,gate=mod.q_proj(x).view(len(x),x.size(1),-1,d*2).chunk(2,-1)
        q=mod.q_norm(q)
        k=mod.k_norm(mod.k_proj(x).view(bh))
    else:
        q=mod.q_proj(x).view(bh)
        k=mod.k_proj(x).view(bh)
    v=mod.v_proj(x).view(bh)
    q=rotate(q.transpose(1,2),cs).float()
    k=rotate(k.transpose(1,2),cs).float()
    return q.reshape(len(x),k.size(1),-1,x.size(1),d),k,v.transpose(1,2).float(),gate
def stages(q,k,orders):
    shape=q.shape
    a=q.flatten(2,3)
    for order in orders:
        a=butterfly(a,order)
        k=butterfly(k,order)
    return a.view(shape),k
def hard(x):
    step=x.abs().amax(-1,keepdim=True).clamp_min(1e-20)/7
    return torch.round(x/step),step
def score(q,k,mode):
    div=q.size(-1)**-.5
    if mode=='reference':
        return (q@k.transpose(-1,-2).unsqueeze(2))*div
    a,u=hard(q)
    b,w=hard(k)
    if mode=='keyonly':
        a,u=q,1.
    if mode=='fp16':w=w.half().float()
    if mode=='p4':
        f,e=torch.frexp(w)
        w=torch.ldexp((f*16).round()/16,e)
    dot=(a@b.transpose(-1,-2).unsqueeze(2))*u*div
    weight=w.transpose(-1,-2).unsqueeze(2)
    if mode in ('flat','half','first','last','reverse'):
        # Query t sees steps through t only, never a future token.
        running=w.cumsum(-2)/torch.arange(1,k.size(2)+1,device=k.device)[None,None,:,None]
        prefix=running.unsqueeze(2)
        weight=prefix if mode=='flat' else (prefix+weight)*.5
        if mode in ('first','last','reverse'):
            t=torch.arange(k.size(2),device=k.device)
            if mode=='reverse':
                weight=w.squeeze(-1)[...,(t[:,None]-t).clamp_min(0)].unsqueeze(2)
            else:
                fixed=w[:,:,:1] if mode=='first' else w
                rest=(w.cumsum(-2)-fixed)/t.clamp_min(1)[None,None,:,None]
                select=(t==0) if mode=='first' else (t[:,None]==t)
                weight=torch.where(select,fixed.unsqueeze(2),rest.unsqueeze(2))
    return dot*weight
def diagnostic(q,k,v,orders,block):
    # Same full-precision input for every intervention. Four prefix endpoints.
    idx=torch.tensor([63,127,255,511],device=q.device)
    mask=torch.arange(k.size(2),device=q.device)[None,:]>idx[:,None]
    ref=score(q.index_select(-2,idx),k,'reference').masked_fill(mask,-torch.inf)
    target=ref.softmax(-1)@v.unsqueeze(2)
    top=ref.topk(2,dim=-1)
    true=top.values[...,0]-top.values[...,1]
    ix=top.indices
    def cut(x):return torch.gather(x,-1,ix)
    out=[]
    for method in ['identity','full','local','transfer','had4']:
        a,b=stages(q.index_select(-2,idx),k,orders[method])
        ai,qa=hard(a)
        bi,kb=hard(b)
        r=(ai@bi.transpose(-1,-2).unsqueeze(2))*qa*(q.size(-1)**-.5)
        w=kb.transpose(-1,-2).unsqueeze(2).expand_as(r)
        p1,p2=cut(r).unbind(-1)
        d1,d2=cut(w).unbind(-1)
        code=.5*(p1-p2)*(d1+d2)
        scale=.5*(p1+p2)*(d1-d2)
        m1,m2=cut(r*w).unbind(-1)
        err=(code+scale-(m1-m2)).abs().amax()
        valid=true>0
        tie=(p1==p2)&valid
        reverse=((p1-p2)*(m1-m2)<0)&valid
        win=reverse&(m1>m2)
        lose=reverse&(m1<m2)
        truth=valid.sum((1,2))
        stats=[truth,tie.sum((1,2)),(tie&(m1>m2)).sum((1,2)),(tie&(m1<m2)).sum((1,2)),win.sum((1,2)),lose.sum((1,2)),
               ((m1>m2)&valid).sum((1,2)),((p1>p2)&valid).sum((1,2)),
               (scale.abs()*valid).sum((1,2)),(code.abs()*valid).sum((1,2)),(true*valid).sum((1,2))]
        yenergy=target.square().sum((1,2,4))
        stats.append(yenergy)
        for alpha in [0.,.25,.5,.75,1.]:
            center=kb.cumsum(-2).index_select(-2,idx)/(idx+1)[None,None,:,None]
            w2=alpha*w+(1-alpha)*center.unsqueeze(2)
            z=(r*w2).masked_fill(mask,-torch.inf)
            yh=z.softmax(-1)@v.unsqueeze(2)
            stats.append((yh-target).square().sum((1,2,4)))
        out.append((method,float(err),torch.stack(stats,dim=-1).cpu().tolist()))
    return out
def fixed_orders(width,K):
    seq=[]
    for order in json.loads((D/'schedule.json').read_text()):
        l,r=torch.tensor(order,device='cuda').chunk(2)
        if width==256:
            l,r=torch.cat([l,l+128]),torch.cat([r,r+128])
        seq.append(torch.cat([l,r])[None,:].expand(K,-1))
    had=[]
    for i in range(int(math.log2(width))):
        j=torch.arange(width,device='cuda')
        l=j[(j&(1<<i))==0]
        had.append(torch.cat([l,l+(1<<i)])[None,:].expand(K,-1))
    orders=dict(reference=[],identity=[],had2=had[:2],had4=had[:4],full=had,transfer=seq,
                fp16=had,p4=had,half=had,flat=had,keyonly=had,first=had,last=had,reverse=had)
    for i in range(5):
        gen=torch.Generator().manual_seed(6840+i)
        seq=[]
        for _ in range(4):
            l,r=torch.randperm(128,generator=gen).cuda().chunk(2)
            if width==256:
                l,r=torch.cat([l,l+128]),torch.cat([r,r+128])
            seq.append(torch.cat([l,r])[None,:].expand(K,-1))
        orders[f'random{i}']=seq
    return orders
def calibrate(layer,x,cs):
    qs,ks=[],[]
    for z in x.split(batch):
        q,k,_,_=components(layer.self_attn,layer.input_layernorm(z),cs)
        qs.append(q[:,:,:,-1].clone())
        ks.append(k)
    a,b=torch.cat(qs),torch.cat(ks)
    orders=[]
    for _ in range(4):
        ms=a.square().mean((0,2))+b.square().mean((0,2))
        l,r=ms.argsort(dim=-1,stable=True).chunk(2,-1)
        ix=torch.cat([l,r.flip(-1)],-1)
        orders.append(ix)
        a,b=butterfly(a,ix),butterfly(b,ix)
    return orders
@torch.inference_mode()
def run(name,model,hold=False,site=False,follow=False):
    torch.cuda.reset_peak_memory_stats()
    cfg=AutoConfig.from_pretrained(str(model),local_files_only=True,trust_remote_code=False)
    hybrid=cfg.model_type=='qwen3_5'
    if hybrid:cfg=cfg.text_config
    root='model.language_model.' if hybrid else 'model.'
    cfg._attn_implementation='sdpa'
    Layer,Rot=(Qwen3_5DecoderLayer,Qwen3_5TextRotaryEmbedding) if hybrid else (MistralDecoderLayer,MistralRotaryEmbedding)
    files=json.loads((model/'model.safetensors.index.json').read_text())['weight_map']
    cache={}
    def param(key):
        shard=files[key]
        if shard not in cache:cache[shard]=safe_open(str(model/shard),framework='pt',device='cpu')
        return cache[shard].get_tensor(key)
    _,cal,ids=blocks(model)[1]
    paths=methods
    if hold or follow:
        import pyarrow.parquet as pq
        from tokenizers import Tokenizer
        tok=Tokenizer.from_file(str(model/'tokenizer.json'))
        text='\n\n'.join(pq.read_table(D/'test-00000-of-00001.parquet',columns=['text'])['text'].to_pylist())
        test=torch.tensor(tok.encode(text,add_special_tokens=False).ids)
        test=test[:test.numel()//T*T].view(-1,T)
        assert torch.equal(test[:128],ids[cal:])
        pick=torch.linspace(128,len(test)-1,B,dtype=torch.float64).round().long()
        if follow:
            assert name=='q35_9b'
            fresh=torch.tensor([i for i in range(128,len(test)) if i not in pick.tolist()])
            take=torch.linspace(0,len(fresh)-1,B,dtype=torch.float64).round().long()
            assert not set(fresh[take].tolist()).intersection(set(pick.tolist()))
            pick=fresh[take]
        assert pick.unique().numel()==B
        assert len(set(map(tuple,torch.cat([ids,test[pick]]).tolist())))==len(ids)+B
        ids=torch.cat([ids[:cal],test[pick]])
        checkpoint=name
        name=name+('_site' if site else '_hold')
        paths=['reference','native','identity','full','flat','half','reverse','first','last','local','transfer']+[f'random{i}' for i in range(5)]
        if site:
            # Selected exclusively from A by total increase in output SSE.
            high,low={'q35_2b':(7,3),'q35_9b':(19,3),'mistral7b':(30,0)}[checkpoint]
            paths=['full','flat','remove_high','remove_low','restore_high','restore_low']
        if follow:
            name=checkpoint+'_follow'
            paths=['reference','exact3','exact19','full','remove3','remove19','identity','identity3','identity19']
        log(name,'test blocks',len(test))
    else:
        ids=ids[:cal+B]
    emb=param(root+'embed_tokens.weight')
    init=emb[ids].to('cuda',torch.bfloat16)
    states={'cal':init[:cal].clone()}
    states.update({method:init[cal:].clone() for method in paths})
    del init
    pos=torch.arange(T,device='cuda')[None,:]
    rope=Rot(cfg).cuda()
    cs=rope(states['cal'],pos[None].expand(3,-1,-1) if hybrid else pos)
    mask=torch.ones(T,T,device='cuda',dtype=torch.bool).triu(1)
    orders=fixed_orders(cfg.head_dim,cfg.num_key_value_heads)
    log(name,'starting',cfg.num_hidden_layers,hashlib.sha256(ids.numpy().tobytes()).hexdigest())
    import os
    with open(os.devnull if hold or follow else D/f'{name}_mechanism.csv','w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow('model layer doc prefix transform decomp_max n tie tie_win tie_loss rescue harm int4_wins flat_wins abs_scale abs_code margin energy err0 err25 err50 err75 err100'.split())
        for i in range(cfg.num_hidden_layers):
            with torch.device('meta'):layer=Layer(cfg,i)
            prefix=root+f'layers.{i}.'
            state={key:param(prefix+key).to(device='cuda',dtype=torch.bfloat16) for key in layer.state_dict()}
            layer.load_state_dict(state,strict=True,assign=True)
            layer.eval()
            attn=getattr(layer,'self_attn',None)
            if attn is not None:
                native_forward=attn.forward
                orders['local']=calibrate(layer,states['cal'],cs)
                def attention(hidden_states,position_embeddings,**kwargs):
                    q,k,v,gate=components(attn,hidden_states,position_embeddings)
                    if mode=='reference' and not (hold or follow):
                        for meth,eps,meas in diagnostic(q,k,v,orders,j):
                            writer.writerows([[name,i,j+jj,p,meth,eps,*obs] for jj,doc in enumerate(meas) for p,obs in zip((64,128,256,512),doc)])
                    decoder=mode
                    if site and mode not in ('full','flat'):
                        selected=i==(high if mode.endswith('high') else low)
                        decoder='flat' if selected==mode.startswith('remove') else 'full'
                    if follow and mode not in ('reference','full','identity'):
                        target=3 if mode.endswith('3') else 19
                        if mode.startswith('exact'):
                            decoder='reference'
                            if i==target:
                                # Exact Q/K dots. Change only the radial normalization
                                # that would result from flattening scales in the Hadamard basis.
                                _,rotated=stages(q,k,orders['full'])
                                w=hard(rotated)[1]
                                mean=w.cumsum(-2)/torch.arange(1,k.size(2)+1,device=k.device)[None,None,:,None]
                                logits=score(q,k,'reference')*(mean.unsqueeze(2)/w.transpose(-1,-2).unsqueeze(2))
                            else:logits=score(q,k,'reference')
                        else:
                            decoder='identity' if mode.startswith('identity') else 'full'
                            a,b=stages(q,k,orders[decoder])
                            logits=score(a,b,'flat' if i==target else decoder)
                    else:
                        a,b=stages(q,k,orders[decoder])
                        logits=score(a,b,decoder)
                    p=logits.masked_fill_(mask,-torch.inf).softmax(-1)
                    y=(p@v.unsqueeze(2)).flatten(1,2).transpose(1,2).to(hidden_states.dtype)
                    if gate is not None:y=y*gate.sigmoid()
                    return attn.o_proj(y.flatten(2)),None
            for mode,stream in states.items():
                if attn is not None:attn.forward=native_forward if mode in ('native','cal') else attention
                for j in range(0,len(stream),batch):
                    y=stream[j:j+batch]
                    y.copy_(layer(y,position_ids=pos,position_embeddings=cs))
            if attn is not None:
                attn.forward=native_forward
                del native_forward,attention
            del layer,state,attn
            f.flush()
            if i%4==3:log(name,'layer',i,'peak MiB',torch.cuda.max_memory_allocated()//1048576)
    del states['cal']
    norm=param(root+'norm.weight').to('cuda').float()
    lm=(param('lm_head.weight') if 'lm_head.weight' in files else emb).to('cuda',torch.bfloat16)
    targets=ids[cal:,1:].cuda()
    with open(D/f'{name}_nll.csv','w',newline='') as out:
        writer=csv.writer(out)
        writer.writerow('model method doc targets nll_sum correct'.split())
        for mode,stream in states.items():
            sums=[]
            for j,z in enumerate(stream.split(1)):
                x=z[0,:-1].float()
                x=x*torch.rsqrt(x.square().mean(-1,keepdim=True)+cfg.rms_norm_eps)
                x=x*(norm+1 if hybrid else norm)
                logits=F.linear(x.bfloat16(),lm).float()
                loss=F.cross_entropy(logits,targets[j],reduction='sum').item()
                correct=(logits.argmax(-1)==targets[j]).sum().item()
                writer.writerow([name,mode,j,T-1,loss,correct])
                sums.append(loss)
                del logits
            log(name,mode,'PPL',math.exp(sum(sums)/(B*(T-1))))
            out.flush()
    log('DONE',name)
if __name__=='__main__':
    for item in sys.argv[1:]:
        name,path=item.split('=',1)
        run(name.removesuffix('_hold').removesuffix('_site').removesuffix('_follow'),Path(path).expanduser(),
            name.endswith(('_hold','_site')),name.endswith('_site'),name.endswith('_follow'))
        torch.cuda.empty_cache()
