"""Paired native attention counterfactuals. Only sealed positions can change."""
from paired30 import *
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
            row=dict(ext_fraction=local(ext),mse_full=local((full-y).square()),mse_clip=local((clip-y).square()),
              extra_ext=local(((clip-y).square()-(full-y).square())*ext),
              extra_other=local(((clip-y).square()-(full-y).square())*~ext),
              kl_full=kl(a),kl_clip=kl(b),kl_ext_repair=kl(logit(torch.where(ext,full,clip))),
              kl_ext_only=kl(logit(torch.where(ext,clip,full))),kl_top_repair=kl(torch.where(top,a,b)),
              kl_first_repair=kl(torch.where(kk<4,a,b)),kl_second_repair=kl(torch.where((kk>=4)&(kk<8),a,b)),
              top_change_full=delta(da),top_change_clip=delta(db),
              mass_first=avg(prob[...,:4].sum(-1)),top_first=avg(imax<4),top_all_first=avg(anymax<4),
              mass_top=delta(prob),top_abs_full=delta(da.abs()),top_abs_clip=delta(db.abs()),
              wmse_full=head(da.square()),wmse_clip=head(db.square()),
              wmse_first_full=head(da.square()*(kk<4)),wmse_first_clip=head(db.square()*(kk<4)),
              altered=local((clip!=full).any(-1)))
            mat=torch.stack(list(row.values()),-1).cpu().tolist()
            for t,values in enumerate(mat):out.append(dict(layer=i,window=2*j+t,**dict(zip(row,values))))
            host.copy_(layer(X,position_ids=pos,position_embeddings=cs))
        if i%7==6:g.log('probe',tag,i,torch.cuda.max_memory_allocated()//1048576)
        del layer,att
    save(g.D/f'{tag}_probe30.csv',out)
    for k0 in row:print(k0,sum(x[k0] for x in out)/len(out))
if __name__=='__main__':runprobe(*sys.argv[1].split('=',1))
