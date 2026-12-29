"""Activation-only prescreen. All examples are from calibration."""
from origin25 import *
@torch.inference_mode()
def run(tag,path):
    g.settings();m=Checkpoint(path)
    E=m.param(m.root+'embed_tokens.weight')
    source=[('validation',m.ids('validation',2048,16,12288))]
    batches=[(s,E[b].bfloat16()) for s,x in source for b in x.split(2)]
    pos,cs=m.position(batches[0][1][:1].cuda())
    ids=torch.arange(95,2048,32,device='cuda')
    idx=torch.arange(2048,device='cuda')[None]
    past=ids[:,None]//64*64>idx
    out=[];screens=[]
    for i in range(m.cfg.num_hidden_layers):
        layer=m.layer(i);att=layer.self_attn
        for j,(ds,host) in enumerate(batches):
            X=host.cuda()
            q,K,V,_=components(att,layer.input_layernorm(X),cs)
            Q=q[...,95::32,:].contiguous()*128**-.5
            x=K.transpose(-1,-2).unflatten(-1,(-1,32))
            a,b=x.aminmax(dim=-1,keepdim=True)
            l,h=fp(a),fp(b)
            c=((x-l)/((h-l)/3).clamp_min(1.e-20)).round().clamp(0,3)
            raw=c*((h-l)/3)+l
            shift=((l-a)+(h-b))/2
            span=(c/3-.5)*((h-b)-(l-a))
            exact=c*((b-a)/3)+a
            new=((x-a)/((b-a)/3).clamp_min(1.e-20)).round().clamp(0,3)*((b-a)/3)+a
            # Expected squared regret under a uniform interior and two extremal observations.
            # Scores use only extrema. Verification uses the original samples and assignments.
            s=(b-a)/3
            harm=((exact-x).square()-(new-x).square()).mean(-1).clamp_min(0)
            pred=torch.zeros_like(s)
            for cutoff in [.5,1.5,2.5]:
                truth=a+s*cutoff
                cut=l+(h-l)*cutoff/3
                cut=torch.maximum(torch.minimum(cut,b),a)
                pred+=(cut-truth).square()/3
            def outer(x):
                lab=((x-l)/((h-l)/3).clamp_min(1.e-20)).round().clamp(0,3)
                return (a+lab*s-x).square()
            pred=pred*30/32+(outer(a)+outer(b))/32
            # Score within one segment and layer, omitting the final native block.
            # Mean activation-only risk, query-weighted proxy and calibration controls.
            E2=Q.square().mean((2,3))
            def chan(A):return A[..., :-2, :].mean((-2,-1))
            stats={}
            for name,tensor in [('risk',pred),('end',(a-l).square()+(b-h).square()),('offset',(a+b).abs()),('span',s.square()),('collision',((l==h)&(a!=b)).float()),('mse',(raw-x).square()),('truth',harm.unsqueeze(-1))]:
                v=chan(tensor)
                stats[name]=v.mean(-1)
                stats[name+'q']=(E2*v).sum(-1)
            for n1,heads in enumerate(torch.stack(list(stats.values()),-1).cpu().tolist()):
                for head,vec in enumerate(heads):
                    out.append(dict(layer=i,head=head,segment=2*j+n1,**dict(zip(stats,vec))))
            host.copy_(layer(X,position_ids=pos,position_embeddings=cs))
        if i%7==0:g.log('validation',tag,i)
        del att,layer
    save(g.D/f'{tag}_val28.csv',out)
    g.log('DONE',tag,len(out))
if __name__=='__main__':run(*sys.argv[1].split('=',1))
