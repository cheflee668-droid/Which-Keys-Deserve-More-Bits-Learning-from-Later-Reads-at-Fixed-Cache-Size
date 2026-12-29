"""RULER with BF16 current block, compressed prefill and greedy generation."""
from krecall39 import *
import rdata39,hashlib,os,json
from public39.eval_synthetic_constants import string_match_all
@torch.inference_mode()
def evaluate(tag,path,size,task,n,shard,num):
    assert tag in ('mini','q25')
    g.settings();m=Checkpoint(path);H=k.matrix(m)
    long29.setup(tag);A.prepare(tag)
    head=m.head();norm=k.weights(m)
    embed=head if 'lm_head.weight' not in m.idx else m.param(m.root+'embed_tokens.weight').cuda()
    layers=[m.layer(i) for i in range(m.cfg.num_hidden_layers)]
    cspos,full=m.position(torch.zeros((1,size,1),device='cuda',dtype=torch.bfloat16))
    eos={m.tok.token_to_id(z) for z in ['<|im_end|>','<|endoftext|>']}
    prefix=f'{tag}_{size}_{task}_{shard}of{num}'
    data=rdata39.make(path,tag+'_'+str(shard),size,task,n)
    memory=torch.empty((len(layers),2,1,m.h,size,128),device='cuda',dtype=torch.bfloat16)
    tail=torch.empty((len(layers),1,64,embed.size(1)),device='cuda',dtype=torch.bfloat16)
    for i,layer in enumerate(layers):
        def fn(hidden_states,position_embeddings,ii=i,**kw):
            att=layers[ii].self_attn
            q,K,V,_=components(att,hidden_states,position_embeddings)
            key,val=memory[ii].unbind(0)
            key[:,:,left:right]=K;val[:,:,left:right]=V
            if left==0:
                nseal=right//64*64
                pre=tuple(a[:,:nseal] for a in full)
                causal37.P=nseal
                kc,vc=cache(mode,att,hidden_states[:,:nseal],q[:,:,:,:nseal],K[:,:,:nseal],V[:,:,:nseal],pre,H,tag,ii)
                out=longatt(q.flatten(1,2).bfloat16(),K.bfloat16(),V.bfloat16(),kc,vc)
                key[:,:,:nseal]=kc;val[:,:,:nseal]=vc
                tail[ii,:,:right-nseal]=hidden_states[:,nseal:]
            else:
                tail[ii,:,left%64]=hidden_states[:,0]
                out=F.scaled_dot_product_attention(q.flatten(1,2).bfloat16(),key[:,:,:right],val[:,:,:right],enable_gqa=True)
                if right%64==0 and mode!='BF':
                    begin=right-64
                    pre=tuple(a[:,begin:right] for a in full)
                    causal37.P=64
                    kk=key[:,:,begin:right].float();vv=val[:,:,begin:right].float()
                    if mode in ('Mass','Raw','First'):
                        pk=prekeys(att,tail[ii]);b=A.shift0(pk,att)
                        if mode=='First':rec=keygrid(pk-b,'F')+b
                        else:rec=A.cells((pk-b).transpose(-1,-2).unflatten(-1,(-1,32)),A.layouts[mode][ii][None,:,:,None,None])[-1].flatten(-2).transpose(-1,-2)+b
                        kc=rotate(rec.bfloat16(),pre);vc=value(vv,'F',H)
                    else:kc,vc=cache(mode,att,tail[ii],q,kk,vv,pre,H,tag,ii)
                    key[:,:,begin:right]=kc;val[:,:,begin:right]=vc
            return att.o_proj(out.transpose(1,2).flatten(2)),None
        layer.self_attn.forward=fn
    dest=g.D/'measure39'/(prefix+'.csv')
    rows=read(dest.with_suffix('.progress')) if dest.with_suffix('.progress').exists() else []
    for j,(prompt,answers,budget) in enumerate(data):
        if j%num!=shard:continue
        ids=m.tok.encode(prompt,add_special_tokens=False).ids
        assert len(ids)+budget<=size and len(ids)>.60*size
        for mode in ['BF','First','KIVI','D64','Raw','Mass']:
            if any(int(x['item'])==j and x['mode']==mode for x in rows):continue
            output=[];left=0;right=len(ids);tokens=torch.tensor([ids],device='cuda')
            for s in range(budget):
                pos=cspos[:,left:right];cs=tuple(u[:,left:right] for u in full)
                x=embed[tokens]
                for layer in layers:x=layer(x,position_ids=pos,position_embeddings=cs)
                last=k.final_logits(x[:,-1],m,norm,head)
                assert torch.isfinite(last).all()
                tokens=last.argmax(-1,keepdim=True);pred=int(tokens)
                if pred in eos:break
                output.append(pred);left=right;right+=1
            response=m.tok.decode(output)
            score=string_match_all([response],[answers])/100
            rows.append(dict(tag=tag,size=size,task=task,item=j,mode=mode,sha=hashlib.sha256(prompt.encode()).hexdigest(),length=len(ids),answers=json.dumps(answers),generated=json.dumps(response),tokens=len(output),score=score))
            save(dest.with_suffix('.progress'),rows)
            g.log(prefix,j,mode,len(ids),len(output),score,torch.cuda.max_memory_allocated()//1048576)
    assert len(rows)==6*len(range(shard,n,num))
    dest.with_suffix('.progress').replace(dest)
if __name__=='__main__':
    tag,path=sys.argv[1].split('=',1)
    for size in [int(t) for t in sys.argv[2].split(',')]:
        for task in ['niah_multikey_3','vt']:
            evaluate(tag,path,size,task,*map(int,sys.argv[3:6]))
            import gc
            gc.collect();torch.cuda.empty_cache()
