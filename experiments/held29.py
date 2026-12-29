"""Separate 8K replication with disjoint token spans immediately after the six parent windows."""
from origin25 import *
from codec29 import grouped,restored,choose
def setup(tag):
    import sys,importlib.util,numpy as np,fit18
    global d
    import eval18 as d
    spec=importlib.util.spec_from_file_location("defect_kernels_local",fit18.ROOT/"attention"/"kernels.py")
    d.Kern=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=d.Kern
    spec.loader.exec_module(d.Kern)
    d.assign={};d.verified=set();d.name=tag;d.using_def=True
    for row in e.read(d.D/(tag+'_def18.csv')):
        key=float(row['target']),int(row['layer'])
        a=d.assign.setdefault(key,[])
        assert len(a)==int(row['pair'])
        a.append(int(row['bit']))
    assert np.mean([b for (u,i),arr in d.assign.items() if u==5.5 for b in arr])==5.5

@torch.inference_mode()
def long(tag,path):
    g.settings()
    m=Checkpoint(path);H=k.matrix(m)
    P=8192;L=2048
    source=torch.cat([m.ids('test',P+L,10,6*32768),m.ids('worked',P+L,4,6*32768)])
    modes=sys.argv[2:]
    if 'def64' in modes:setup(tag)
    pos,cs=m.position(torch.zeros((1,P+L,1),device='cuda',dtype=torch.bfloat16))
    assert cs[0].dtype==torch.bfloat16 and cs[1].abs().mean()>.1
    sub=tuple(x[:,:P] for x in cs);future=tuple(x[:,P:] for x in cs)
    E=m.param(m.root+'embed_tokens.weight')
    state=E[source].bfloat16().contiguous()
    prefix=state[:,:P].contiguous()
    states={n:state[:,P:].contiguous().clone() for n in modes}
    const=torch.load(g.D/f'{tag}_const25.pt',weights_only=True,map_location='cpu').float().cuda()
    mask=torch.cat((torch.ones((L,P),dtype=torch.bool,device='cuda'),k.mask8(L,'cuda')),1)
    for i in range(m.cfg.num_hidden_layers):
        layer=m.layer(i);att=layer.self_attn;native=att.forward
        st=const[i]
        for j,block in enumerate(prefix.split(1)):
            h=block.cuda();u=layer.input_layernorm(h)
            _,K,V,_=components(att,u,sub)
            pk=prekeys(att,u)
            avg=pk.mean(2,keepdim=True).bfloat16().float()
            block.copy_(layer(h,position_ids=pos[:,:P],position_embeddings=sub))
            def readout(z,p,rc):
                if mode=='def64':
                    d.current=i;d.before=p.bfloat16();d.rope=rc
                    return d.defect_keys(tag,p.size(2),5.5).bfloat16()
                if '_' in mode:
                    kind,cnt=mode.split('_')
                    mu=st[1] if att.k_proj.bias is None else att.k_proj.bias.view(-1,128).float()
                    offset=mu[None,:,None,None,:].expand(1,-1,1,2,128).flatten(-2).unsqueeze(-1)
                    result=restored(choose(grouped(p),offset,kind,int(cnt))[0])
                    return rotate(result.bfloat16(),rc).bfloat16()
                if mode=='bf':return z.bfloat16()
                if mode=='pro':
                    return rotate((quant(p-avg,'end')+avg).bfloat16(),rc).bfloat16()
                return origin(mode,z,p,rc,st).bfloat16()
            def writer(v):
                if mode=="def64":return d.defect_values(v,64).bfloat16()
                return v.bfloat16() if mode=='bf' else next(g.apply(v,'r',H,[9])).bfloat16()
            def use(hidden_states,position_embeddings,**kw):
                q,x,v,_=components(att,hidden_states,position_embeddings)
                shortkeys=prekeys(att,hidden_states)
                n=L-64
                pair=torch.cat([readout(K,pk,sub),readout(x[:,:,:n],shortkeys[:,:,:n],tuple(y[:,:n] for y in future)),x.bfloat16()],2)
                values=torch.cat([writer(V),writer(v[:,:,:n]),v.bfloat16()],2)
                y=F.scaled_dot_product_attention(q.flatten(1,2).bfloat16(),pair,values,attn_mask=mask,enable_gqa=True)
                return att.o_proj(y.transpose(1,2).flatten(2)),None
            att.forward=use
            for mode,Y in states.items():
                z=Y[j:j+1]
                z.copy_(layer(z.cuda(),position_ids=pos[:,P:],position_embeddings=future))
            att.forward=native
            del h,u,pk,K,V,avg,use,writer,readout
        del layer,att,native
        if i%4==3:g.log('long',tag,i,torch.cuda.max_memory_allocated()//2**20)
    head=m.head();norm=k.weights(m);out=[]
    for mode,Y in states.items():
        for j,seq in enumerate(Y):
            logits=k.final_logits(seq[:-1].cuda(),m,norm,head)
            loss=F.cross_entropy(logits,source[j,P+1:].cuda(),reduction='mean').item()
            out.append(dict(method=mode,source='wiki' if j<10 else 'gsm',window=j,labels=L-1,nll=loss))
            del logits
        g.log(tag,mode,sum(t['nll'] for t in out[-14:])/14)
        save(g.D/(tag+'_prefix29_'+os.getenv('GROUP29','all')+'.csv'),out)
if __name__=='__main__':
    tag,path=sys.argv[1].split('=',1)
    long(tag,path)
