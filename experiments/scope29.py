"""Freeze native Q and K. Measure three distinct losses on the same writes."""
from origin25 import *
from codec29 import grouped,restored,choose,labels,cast
@torch.inference_mode()
def run(tag,path):
    g.settings();m=Checkpoint(path)
    extra=torch.load(g.D/f'{tag}_const25.pt',weights_only=True,map_location='cpu').float().cuda()
    E=m.param(m.root+'embed_tokens.weight')
    ids=torch.cat([m.ids(ds,32768,6,0)[:,2048:4096] for ds in ('test','worked')])
    states=[E[s].bfloat16() for s in ids.split(2)]
    pos,cs=m.position(states[0][:1].cuda())
    jj=torch.arange(95,2048,32,device='cuda')
    kk=torch.arange(2048,device='cuda')[None]
    sealed=jj[:,None]//64*64>kk
    methods=['pre','all','risk_32','end_32','mse_32','gain_32','free_0','edfree_0','best_0','direct_32','endpoint_32','risk_8','end_8','mse_8','risk_3','end_3','mse_3','joint_32','jfree_0','joint_3','joint_8']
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
            y=grouped(prekeys(att,u))
            a,b=y.aminmax(dim=-1,keepdim=True)
            c,ideal=labels(y,a,b)
            def regret(off):
                n,_=labels(y-off,cast(a-off),cast(b-off))
                return ((a+n*((b-a)/3)-y).square()-(ideal-y).square()).mean(-1,True).clamp_min(0)
            r,s=regret(0.),regret(bias)
            def avg(t):return t[:,:,:-1].float().flatten(1).mean(-1)
            decisions={}
            for name in methods:
                if name=='pre' or name=='all':
                    o=0 if name=='pre' else bias
                    msk=torch.full_like(a,name=='all',dtype=torch.bool)
                    rec=labels(y-o,cast(a-o),cast(b-o))[1]+o
                else:
                    what,num=name.split('_')
                    rec,msk=choose(y,bias,what,int(num))
                decisions[name]=msk
                keys=rotate(restored(rec).bfloat16(),cs).float()
                logits=torch.where(sealed,Q@keys.mT.unsqueeze(2),z)
                kl=(logits.logsumexp(-1)-base-(prob*(logits-z).nan_to_num(0)).sum(-1)).flatten(1).mean(1)*1000
                mse=avg((rec-y).square())
                risk=avg(torch.where(msk,s,r))
                if name=='pre':base_mse=mse
                if name=='all':all_mse=mse
                ov=avg(msk & decisions.get('risk_32',torch.zeros_like(msk)))
                if name in ('all','pre'):ov=avg(msk)*.125
                fields=torch.stack([avg(msk),ov,kl,mse,risk],-1)
                for m1,v in enumerate(fields.cpu().tolist()):
                    out.append(dict(layer=i,window=j*2+m1,method=name,rate=v[0],overlap=v[1],kl=v[2],mse=v[3],assignment=v[4]))
            host.copy_(layer(X,position_ids=pos,position_embeddings=cs))
        if i%7==6:g.log('panel',tag,i,torch.cuda.max_memory_allocated()//1048576)
        del layer,att
    save(g.D/f'{tag}_scope29.csv',out)
    for name in methods:
        f=[t for t in out if t['method']==name]
        print(name,*[round(sum(t[k] for t in f)/len(f),7) for k in ['rate','kl','mse','assignment']],flush=True)
if __name__=='__main__':run(*sys.argv[1].split('=',1))
