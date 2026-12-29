'''Exact clipped-group count under the published adaptive writer, on unmodified attention inputs.'''
from paired30 import *
from codec29 import RHO,cast
@torch.inference_mode()
def count(tag,path):
    g.settings();m=Checkpoint(path)
    data=torch.load(g.D/f'{tag}_const25.pt',weights_only=True,map_location='cpu').float().cuda()
    ids=torch.cat([m.ids(ds,32768,6,0)[:,2048:4096] for ds in ('test','worked')])
    states=m.param(m.root+'embed_tokens.weight')[ids].bfloat16()
    pos,cs=m.position(states[:1].cuda());out=[]
    for i in range(m.cfg.num_hidden_layers):
        l=m.layer(i);a=l.self_attn
        mu=data[i,1] if a.k_proj.bias is None else a.k_proj.bias.view(-1,128).float()
        m0=mu[None,:,None,None,:].expand(1,-1,1,2,128).flatten(-2).unsqueeze(-1)
        for j,host in enumerate(states.split(2)):
            X=host.cuda()
            y=grouped(prekeys(a,l.input_layernorm(X)))[:,:,:-1]
            lo,hi=y.aminmax(dim=-1,keepdim=True)
            pad=(1-RHO)*.5*(hi-lo)
            def err(off,d):
                l1,h1=cast(lo-off+d),cast(hi-off-d)
                return (y-off-labels(y-off,l1,h1)[1]).square().mean(-1,True)
            f0,g0,f1,g1=[err(o,d) for o in [0.,m0] for d in [0.,pad]]
            on=torch.minimum(f1,g1)<torch.minimum(f0,g0)
            pick=torch.where(on,g1<f1,g0<f0)
            z,act=choose(y,m0,'fit',0)
            assert torch.equal(act,on)
            off=torch.where(on,m0,0.)
            dx=torch.where(pick,pad,0.)
            assert torch.equal(z,labels(y-off,cast(lo-off+dx),cast(hi-off-dx))[1]+off)
            n=pick[0].numel()
            for h in range(len(host)):
                out.append(dict(layer=i,window=j*2+h,groups=n,clipped=int(pick[h].sum()),shifted=int(on[h].sum()),mse=float((y[h]-z[h]).square().mean())))
            host.copy_(l(X,position_ids=pos,position_embeddings=cs))
        del l,a
        if i%8==0:g.log(tag,'count',i)
    save(g.D/f'{tag}_count31.csv',out)
    g.log('DONE',tag,sum(x['clipped'] for x in out)/sum(x['groups'] for x in out))
if __name__=='__main__':count(*sys.argv[1].split('=',1))
