"""Stream model layers, feed the same WikiText validation data to upstream codecs."""
from score40 import *
from codecs41 import HL,rd,alloc,chan,root
import torch.nn as nn,pickle,os,time
out=root/'measure41'
def lname(i,side):return 'model.layers.%d.self_attn.%s_proj'%(i,side)
def allocate(tag,total):
    a=out/(tag+'_bits41.pt')
    argv=sys.argv
    try:
        sys.argv=['run_bit_allocation.py','--stats_path',str(out/(tag+'_stats41.pt')),'--total_bits_k',str(total),'--total_bits_v',str(total),'--min_bits','0','--max_bits','16','--sigma2_normalization','per_layer','--w_normalization','per_layer','--protect_first_n_layers','3','--protect_bits_per_dim_v','2','--protect_bits_per_dim_k','3','--output_path',str(a)]
        alloc.main()
    finally:sys.argv=argv
    obj=torch.load(a,map_location='cpu',weights_only=False)['bit_alloc']
    return {k:torch.cat([x.view(-1) for h,x in sorted(b.items())]).long() for k,b in obj.items()}
def finish(tag,depth,heads):
    budget=depth*(heads*128*5//2-16*(heads//min(4,heads)))
    request=budget
    for retry in range(5):
        bits=allocate(tag,request)
        assert all((t>=0).all() and (t<=16).all() and len(t)==128*heads for t in bits.values())
        used=sum(int(t.sum()) for t in bits.values())
        print('allocation',tag,used,2*budget,flush=True)
        if used<=2*budget:break
        request-=(used-2*budget+1)//2
    assert used<=2*budget and used>1.93*budget
    weights=torch.load(out/(tag+'_chan41.pt'),map_location='cpu',weights_only=True)
    rows=[]
    for i in range(depth):
        widths=weights[0][1][i].tolist()
        assert sum(widths)==heads*256
        rows.append(dict(layer=i,heads=heads,groups=heads//min(4,heads),chanbits=json.dumps(widths),chanperm=json.dumps(weights[0][2][i].tolist()),akey=json.dumps(bits[lname(i,'k')].tolist()),aval=json.dumps(bits[lname(i,'v')].tolist())))
    torch.save(bits,out/(tag+'_alloc41.pt'))
    f=out/(tag+'_maps41.csv');save(f.with_suffix('.part'),rows);f.with_suffix('.part').replace(f)
@torch.no_grad()
def fit(tag,path):
    g.settings()
    torch.set_num_threads(4)
    m=Checkpoint(path);cfg=m.cfg;depth=cfg.num_hidden_layers
    ids=m.ids('validation',512,8,0)
    E=m.param(m.root+'embed_tokens.weight')
    batches=[E[x].bfloat16() for x in ids.split(2)]
    del E
    pos,cs=m.position(batches[0][:1].cuda())
    prof=[];sig={};wo={};wk={}
    ng=m.h//min(4,m.h);ranks=[128*m.h//ng]*ng
    for i in range(depth):
        layer=m.layer(i);att=layer.self_attn
        inputs=[];keys=[];vals=[]
        for b in batches:
            X=b.cuda();u=layer.input_layernorm(X)
            inputs.append(u.cpu())
            q,K,V,_=components(att,u,cs)
            keys.append(K.cpu());vals.append(V.cpu())
            b.copy_(layer(X,position_ids=pos,position_embeddings=cs))
        def profile(arr):
            Y=torch.cat(arr)
            return (Y.amax(2)-Y.amin(2)).mean(0).flatten().float()
        prof.append((profile(keys),profile(vals)))
        X=torch.cat(inputs).float()
        del layer,keys,vals,inputs
        gram=(X.transpose(1,2)@X).sum(0).double()
        try:chol=torch.linalg.cholesky(gram).float()
        except RuntimeError:
            shift=-torch.linalg.eigvalsh(gram)[0]+1.e-3
            chol=torch.linalg.cholesky(gram+shift*torch.eye(len(gram),dtype=gram.dtype)).float()
        del gram
        # The upstream decomposition is full rank. All statistics use the native layer inputs.
        layername='model.layers.%d.self_attn'%i
        model=nn.Module();model.config=cfg
        a=nn.Module();a.o_proj=att.o_proj.cpu().float()
        qq=att.q_proj.cpu().float()(X)
        state={}
        for side in 'kv':
            proj=getattr(att,side+'_proj').cpu().float()
            proj.scaling_diag_matrix=chol
            mod=HL.from_linear_whiten(proj,ranks)
            key=lname(i,side);setattr(a,side+'_proj',mod)
            latent=mod.project_to_latent(X)
            sig[key]=latent.square().mean((0,1))
            scale=torch.quantile(latent.abs().reshape(-1,latent.shape[-1]),.99,dim=0).clamp_min(1e-8)
            state[side]=(mod.state_dict(),scale)
        # Feed exactly the module names expected by the official RD extraction functions.
        model.named_modules=lambda:iter([(layername,a),(lname(i,'k'),a.k_proj),(lname(i,'v'),a.v_proj)])
        wk.update(rd.compute_key_distortion_weights(model,{lname(i,'k'):[qq]}))
        wo.update(rd.extract_w_o_weights(model))
        assert lname(i,'k') in wk and layername in wo
        torch.save(state,out/(tag+'_L%02d.pt'%i))
        del model,state,qq,att,X,a,mod,proj,chol,latent
        if i%2==0:g.log(tag,'fit',i,torch.cuda.max_memory_allocated()//1048576)
    # Only our locally generated range profiles are read through ChanMix's pickle interface.
    profile_path=out/(tag+'_cm41.pkl')
    profile_path.write_bytes(pickle.dumps(prof))
    cfg.hidden_size=cfg.num_attention_heads*128
    torch.save(chan(cfg,profile_path),out/(tag+'_chan41.pt'))
    # Gradient statistics do not enter this configuration. K and V weights are both specified explicitly.
    rd.save_rd_statistics(sig,{k:torch.ones_like(v) for k,v in sig.items()},str(out/(tag+'_stats41.pt')),w_o=wo,w_k_distortion=wk)
    finish(tag,depth,m.h)
    g.log('done calibration',tag)
if __name__=='__main__':fit(*sys.argv[1].split('=',1))
