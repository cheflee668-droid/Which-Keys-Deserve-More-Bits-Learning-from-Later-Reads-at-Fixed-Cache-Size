"Paired sink interventions on identical native queries and logit-mass test."
from guard32 import *
from paired30 import alternatives,grouped,restored
def avg(t):return t.float().flatten(1).mean(-1)
def probes(P,s,q,K,cs):
    u,f,a,_=options(P,s)
    qr=rotprobe(q,tuple(t[:,64:65,None,:] for t in cs))
    z=probe(qr,K)
    prob=z.softmax(-1)
    gain=(u-f.bfloat16().float()).square()-(u-a.bfloat16().float()).square()
    choose=(gain*(prob.mean(-2,True)+1/256)).sum(-1,True)>0
    def logits(V):return probe(qr,rotate(reassemble(V),cs).float())
    cand=torch.where(choose,a,f)
    x0,x1=logits(f),logits(cand)
    def score(x):
        c=-(prob*x.log_softmax(-1)).sum(-1)
        m=x.logsumexp(-1)-z.logsumexp(-1)
        return c.mean(-1), (c.double()+m.double().expm1()-m.double()).mean(-1)
    b0,r0=score(x0);b1,r1=score(x1)
    gate=b1<b0;mass=r1<r0
    def actual(mask):
        X=reassemble(torch.where(mask[...,None,None],cand,f))
        X[:,:,:64]=anchor(P,s)
        return rotate(X,cs).float()
    # Compare the reader shift bound with the observed change on block pairs 1->2,...,30->31.
    end=slice(1,-1)
    def gain_parts(w,l,h):
        p=w.softmax(-1);r=l.softmax(-1);d=h-l
        return p,r,d,(p*d).sum(-1)+l.logsumexp(-1)-h.logsumexp(-1)
    def future(Y):return probe(q[:,:,:,128:],Y[:,:,64:-64])
    p,r,d,J=gain_parts(z[:,:,end],x0[:,:,end],x1[:,:,end])
    pp,rr,dd,j=gain_parts(future(K),future(rotate(reassemble(f),cs).float()),future(rotate(reassemble(cand),cs).float()))
    osc=lambda x:x.amax(-1)-x.amin(-1)
    tv=lambda a,b:(a-b).abs().sum(-1)*.5
    B=osc(d-dd)+osc(d)*tv(p,pp)+torch.log1p(osc(d).double().expm1()*tv(r,rr))
    delta=(J-j).abs()
    assert (B+.0001>=delta).all() and torch.isfinite(B).all()
    ok=gate[:,:,end]
    stats={'accepted':avg(gate[:,:,1:]),'massaccept':avg(mass[:,:,1:]),'different':avg((gate!=mass)[:,:,1:]),
       'abs_change':avg(delta.mean(-1)*ok),'bound':avg(B.mean(-1)*ok),'accepted_pairs':avg(ok),
       'cert':avg(ok&(J.mean(-1)>B.mean(-1))),'later':avg(ok&(j.mean(-1)>0))}
    return actual(gate),actual(mass),stats
@torch.inference_mode()
def test(tag,path):
    g.settings();m=Checkpoint(path)
    extra=torch.load(g.D/f'{tag}_const25.pt',weights_only=True,map_location='cpu').float().cuda()
    E=m.param(m.root+'embed_tokens.weight')
    ids=torch.cat([m.ids(ds,32768,6,0)[:,2048:4096] for ds in ('test','worked')])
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
            A,B,row=probes(P,s,q,K,cs)
            for name,Y in [('Local',A),('Mass',B)]:
                ell=lp(Y)
                row[name]=kl(ell);row[name+'_mass']=mass(ell)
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
    save(g.D/'measure37'/f'{tag}_native.csv',out)
    print('DONE',tag,flush=True)
if __name__=='__main__':test(*sys.argv[1].split('=',1))
