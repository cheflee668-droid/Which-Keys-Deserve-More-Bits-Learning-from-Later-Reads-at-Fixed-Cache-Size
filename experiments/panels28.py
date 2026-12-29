"""Held-out fixed-label interventions, multiple partitions, endpoint-only prediction."""
from origin25 import *
@torch.inference_mode()
def run(tag,path):
    g.settings();m=Checkpoint(path)
    E=m.param(m.root+'embed_tokens.weight')
    source=[('wiki',m.ids('test',32768,6,0)[:,2048:4096]),('gsm',m.ids('worked',32768,6,0)[:,2048:4096])]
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
            z=(Q@K.mT.unsqueeze(2)).masked_fill(ids[:,None]<idx,-torch.inf).double()
            p=z.softmax(-1);base=z.logsumexp(-1)
            red=lambda x:x.flatten(2).sum(-1)
            def blocks(n):return z.unflatten(-1,(-1,n)).logsumexp(-1),p.unflatten(-1,(-1,n)).sum(-1)
            def split(y,n):
                if n==96:return F.pad(y,(32,32),value=-torch.inf).unflatten(-1,(-1,64))
                return y.unflatten(-1,(-1,n))
            sizes=[32,64,96,128,256]
            parts=[(split(z,n).logsumexp(-1),split(p,n).clamp_min(0).sum(-1)) for n in sizes]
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
            def flat(v):return v[...,:-2].flatten(1)
            risk=flat(harm)
            count=risk.size(1)
            top=math.ceil(.01*count)
            ideal=risk.topk(top,dim=1).values.sum(1)
            records=dict(total=risk.sum(1),ideal=ideal)
            for name,v in [('predict',pred),('round',(a-l).square()+(b-h).square()),('span',s.square()),('offset',(a+b).abs()),('collide',((h==l)&(b!=a)).float())]:
                score=flat(v.squeeze(-1))
                boundary=score.topk(top,dim=1).values[:,-1:]
                mask=score>boundary
                tie=score==boundary
                fraction=(top-mask.sum(1))/tie.sum(1)
                records[name]=(risk*mask).sum(1)+(risk*tie).sum(1)*fraction
            for n1,vec in enumerate(torch.stack(list(records.values()),-1).cpu().tolist()):
                screens.append(dict(layer=i,segment=2*j+n1,groups=count,quota=top,**dict(zip(records,vec))))
            values={}
            for bits in [3,4]:
                M=(1<<bits)-1
                cc=((x-l)/((h-l)/M).clamp_min(1.e-20)).round().clamp(0,M)
                ref=((x-a)/((b-a)/M).clamp_min(1.e-20)).round().clamp(0,M)
                for action,grid in [('raw',cc*((h-l)/M)+l),('both',cc*((b-a)/M)+a),('assign',ref*((b-a)/M)+a)]:
                    dx=grid.flatten(-2).transpose(-1,-2).bfloat16().float()-K
                    u=(Q@dx.mT.unsqueeze(2)*past).double()
                    values['D'+action+str(bits)]=red((z+u).logsumexp(-1)-base-(p*u).sum(-1))
            
            for key,grid in [('raw',raw),('mid',raw-shift),('width',raw-span),('both',exact),('assign',new)]:
                dx=grid.flatten(-2).transpose(-1,-2).bfloat16().float()-K
                u=((Q@dx.mT.unsqueeze(2))*past).double()
                r=z+u
                D=r.logsumexp(-1)-base
                values['D'+key]=red(D-(p*u).sum(-1))
                for n,(Z,mass) in zip(sizes,parts):
                    delta=(split(r,n).logsumexp(-1)-Z).nan_to_num(0.)
                    values['M'+str(n)+key]=red(D-(mass*delta).sum(-1))
            a=torch.stack(list(values.values()),-1).cpu().tolist()
            for v,heads in enumerate(a):
                for h,vals in enumerate(heads):out.append(dict(layer=i,head=h,dataset=ds,segment=2*j+v,rows=m.g*62,**dict(zip(values,vals))))
            host.copy_(layer(X,position_ids=pos,position_embeddings=cs))
        if i%6==0:g.log('midpoint',tag,i)
        del layer,att
    save(g.D/f'{tag}_panels28.csv',out);save(g.D/f'{tag}_risk28.csv',screens);g.log('DONE midpoint',tag,len(out))
if __name__=='__main__':run(*sys.argv[1].split('=',1))