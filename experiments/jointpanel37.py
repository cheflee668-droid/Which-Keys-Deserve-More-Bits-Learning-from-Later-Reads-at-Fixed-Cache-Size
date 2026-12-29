"Native KL and MSE on the exact 24 decoder segments, paired by parent window."
from guard32 import *
from paired30 import alternatives,grouped,restored
def avg(t):return t.float().flatten(1).mean(-1)
@torch.inference_mode()
def test(tag,path):
    g.settings();m=Checkpoint(path)
    extra=torch.load(g.D/f'{tag}_const25.pt',weights_only=True,map_location='cpu').float().cuda()
    E=m.param(m.root+'embed_tokens.weight')
    ids=torch.cat([x for x,_ in k.select(m,'text')])
    assert tuple(ids.shape)==(24,2048)
    states=[E[s].bfloat16() for s in ids.split(3)]
    pos,cs=m.position(states[0][:1].cuda())
    jj=torch.arange(95,2048,32,device='cuda')
    kk=torch.arange(2048,device='cuda')[None]
    sealed=jj[:,None]//64*64>kk
    out=[]
    for i in range(m.cfg.num_hidden_layers):
        layer=m.layer(i);att=layer.self_attn
        mu=extra[i,1] if att.k_proj.bias is None else att.k_proj.bias.view(-1,128).float()
        bias=mu[None,:,None,None,:].expand(1,-1,1,2,128).flatten(-2).unsqueeze(-1)
        for j,host in enumerate(states):
            X=host.cuda();u=layer.input_layernorm(X)
            q,K,_,_=components(att,u,cs)
            P=prekeys(att,u)
            Q=q[...,95::32,:].contiguous()*128**-.5
            z=(Q@K.mT.unsqueeze(2)).masked_fill(jj[:,None]<kk,-1.e30)
            LP=z.log_softmax(-1);prob=LP.exp()
            def lp(Y):return torch.where(sealed,Q@Y.mT.unsqueeze(2),z).log_softmax(-1)
            def kl(L):return 1000*avg((prob*(LP-L)).sum(-1))
            def mass(L):
                pb=lambda a:a.unflatten(-1,(-1,64)).logsumexp(-1)
                base=pb(LP)
                return 1000*avg((base.exp()*(base-pb(L))).sum(-1))
            s=torch.zeros_like(P[:,:,:1]) if att.k_proj.bias is None else att.k_proj.bias.view(1,-1,1,128).float()
            row={}
            full,plus,_=alternatives(grouped(P),bias)
            for name,Y in [('Gain',restored(full)),('Plus',restored(plus))]:
                Z=rotate(Y.bfloat16(),cs).float()
                for pref in [0,4,64]:
                    cols=slice(pref,1984)
                    row[name+str(pref)+'_MSE']=avg((Y[:,:,cols]-P[:,:,cols]).square())
                    row[name+str(pref)+'_KL']=kl(lp(torch.where((kk<pref).unsqueeze(-1),K,Z)))
            arr=torch.stack(list(row.values()),-1)
            assert torch.isfinite(arr).all()
            for k0,vals in enumerate(arr.tolist()):
                out.append(dict(layer=i,item=j*3+k0,**dict(zip(row,vals))))
            host.copy_(layer(X,position_ids=pos,position_embeddings=cs))
        if i%4==0:g.log(tag,'layer',i,torch.cuda.max_memory_allocated()//1048576)
        del layer,att
    save(g.D/'measure37'/f'{tag}_jointpanel.csv',out)
    print('DONE',tag,flush=True)
if __name__=='__main__':test(*sys.argv[1].split('=',1))
