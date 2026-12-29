"""Oracle repair of location or width while keeping the original codes. No decoder claim."""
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
    out=[]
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
            parts=[blocks(n) for n in (32,64)]
            x=K.transpose(-1,-2).unflatten(-1,(-1,32))
            a,b=x.aminmax(dim=-1,keepdim=True)
            l,h=fp(a),fp(b)
            c=((x-l)/((h-l)/3).clamp_min(1.e-20)).round().clamp(0,3)
            raw=c*((h-l)/3)+l
            shift=((l-a)+(h-b))/2
            span=(c/3-.5)*((h-b)-(l-a))
            exact=c*((b-a)/3)+a
            new=((x-a)/((b-a)/3).clamp_min(1.e-20)).round().clamp(0,3)*((b-a)/3)+a
            values={}
            for key,grid in [('raw',raw),('mid',raw-shift),('width',raw-span),('both',exact),('assign',new)]:
                dx=grid.flatten(-2).transpose(-1,-2).bfloat16().float()-K
                u=((Q@dx.mT.unsqueeze(2))*past).double()
                r=z+u
                D=r.logsumexp(-1)-base
                values['D'+key]=red(D-(p*u).sum(-1))
                for n,(Z,mass) in zip((32,64),parts):
                    delta=(r.unflatten(-1,(-1,n)).logsumexp(-1)-Z).nan_to_num(0.)
                    values['M'+str(n)+key]=red(D-(mass*delta).sum(-1))
            a=torch.stack(list(values.values()),-1).cpu().tolist()
            for v,heads in enumerate(a):
                for h,vals in enumerate(heads):out.append(dict(layer=i,head=h,dataset=ds,segment=2*j+v,rows=m.g*62,**dict(zip(values,vals))))
            host.copy_(layer(X,position_ids=pos,position_embeddings=cs))
        if i%6==0:g.log('midpoint',tag,i)
        del layer,att
    save(g.D/f'{tag}_rotary25.csv',out);g.log('DONE midpoint',tag,len(out))
if __name__=='__main__':run(*sys.argv[1].split('=',1))