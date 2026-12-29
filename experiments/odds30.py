"""Paired native attention counterfactuals. Only sealed positions can change."""
from levels30 import *
@torch.inference_mode()
def runprobe(tag,path):
    g.settings();m=Checkpoint(path)
    extra=torch.load(g.D/f'{tag}_const25.pt',weights_only=True,map_location='cpu').float().cuda()
    E=m.param(m.root+'embed_tokens.weight')
    ids=torch.cat([m.ids(ds,32768,6,0)[:,2048:4096] for ds in ('test','worked')])
    states=[E[s].bfloat16() for s in ids.split(2)]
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
            X=host.cuda()
            u=layer.input_layernorm(X)
            q,K,_,_=components(att,u,cs)
            Q=q[...,95::32,:].contiguous()*128**-.5
            z=(Q@K.mT.unsqueeze(2)).masked_fill(jj[:,None]<kk,-torch.inf)
            prob=z.softmax(-1)
            base=z.logsumexp(-1)
            imax=z.masked_fill(~sealed,-torch.inf).argmax(-1,True)
            anymax=z.argmax(-1,True)
            top=imax==kk
            y=grouped(prekeys(att,u))
            full,clip,ext=alternatives(y,bias)
            def avg(t):return t.float().flatten(1).mean(-1)
            def local(t):return avg(t[:,:,:-1])
            def logit(rec):
                keys=rotate(restored(rec).bfloat16(),cs).float()
                return torch.where(sealed,Q@keys.mT.unsqueeze(2),z)
            def kl(l):
                return 1000*avg(l.logsumexp(-1)-base-(prob*(l-z).nan_to_num(0)).sum(-1))
            a,b=logit(full),logit(clip)
            da=(a-z).nan_to_num(0)
            db=(b-z).nan_to_num(0)
            def delta(t):return avg(t.gather(-1,imax))
            def head(t):return avg((t*prob).sum(-1))
            def odds(l):
                return l.gather(-1,imax).squeeze(-1)-l.masked_fill(top,-torch.inf).logsumexp(-1)
            baseodds=odds(z)
            mass=baseodds.sigmoid()
            def separate(t):
                diff=t-baseodds
                kl2=F.softplus(t)-F.softplus(baseodds)-mass*diff
                return avg(diff),1000*avg(kl2)
            df,kf=separate(odds(a));dc,kc=separate(odds(b))
            static=0 if att.k_proj.bias is None else bias
            values={}
            for name in ('uniform','contract','inside','outside'):
                t=codegrid(y-static,name)+static
                l=logit(t)
                values['mse_'+name]=local((t-y).square())
                values['kl_'+name]=kl(l)
                values['odds_'+name],values['binary_'+name]=separate(odds(l))
            row=dict(kl_full=kl(a),kl_clip=kl(b),odds_full=df,odds_clip=dc,
                     binary_full=kf,binary_clip=kc,mass_top=avg(mass),**values)
            mat=torch.stack(list(row.values()),-1).cpu().tolist()
            for t,values in enumerate(mat):out.append(dict(layer=i,window=2*j+t,**dict(zip(row,values))))
            host.copy_(layer(X,position_ids=pos,position_embeddings=cs))
        if i%7==6:g.log('odds',tag,i,torch.cuda.max_memory_allocated()//1048576)
        del layer,att
    save(g.D/f'{tag}_odds30.csv',out)
    for k0 in row:print(k0,sum(x[k0] for x in out)/len(out))
if __name__=='__main__':runprobe(*sys.argv[1].split('=',1))
