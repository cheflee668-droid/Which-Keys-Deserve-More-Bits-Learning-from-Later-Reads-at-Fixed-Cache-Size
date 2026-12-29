"""A separate absolute-position, biased architecture with 64-wide attention heads."""
from origin25 import *
from transformers import AutoTokenizer
from large_models import pq
from scale_study import corpus
@torch.inference_mode()
def run(tag,path):
    g.settings()
    path=Path(path)
    state=torch.load(path/'pytorch_model.bin',weights_only=True,map_location='cpu')
    keys=list(state)
    g.log('checkpoint',tag,keys[:2])
    def param(name):
        for pfx in ('model.decoder.','decoder.'):
            if pfx+name in state:return state[pfx+name].cuda().bfloat16()
        raise KeyError(name)
    tok=AutoTokenizer.from_pretrained(str(path),local_files_only=True)
    def blocks(ds):
        if ds=='gsm':
            s='\n\n'.join(p['question'].strip()+'\n'+p['answer'].strip() for p in corpus('gsm.parquet'))
        else:s='\n\n'.join(pq.read_table(g.D/(ds+'-00000-of-00001.parquet'),columns=['text'])['text'].to_pylist())
        return torch.tensor(tok.encode(s,add_special_tokens=False),device='cuda')
    S=2048
    seq=torch.cat([blocks('validation')[12288:12288+16*S].view(16,S)]+[blocks(ds)[:6*32768].view(6,-1)[:,2048:4096] for ds in ('test','gsm')])
    emb=param('embed_tokens.weight')
    X=emb[seq]+param('embed_positions.weight')[2:2050][None]
    modes=['raw','bias','mean','both','assign']
    ids=torch.arange(95,S,32,device='cuda');idx=torch.arange(S,device='cuda')[None]
    past=ids[:,None]//64*64>idx
    logs=[]
    for i in range(12):
        def f(z):return param(f'layers.{i}.'+z)
        def norm(x,name):return F.layer_norm(x,(768,),f(name+'.weight'),f(name+'.bias'),1e-5)
        def fc(x,name):return F.linear(x,f(name+'.weight'),f(name+'.bias'))
        y=norm(X,'self_attn_layer_norm')
        q,K,v=[fc(y,'self_attn.'+n+'_proj').view(len(seq),S,12,64).transpose(1,2) for n in 'qkv']
        a=F.scaled_dot_product_attention(q,K,v,is_causal=True)
        X=X+fc(a.transpose(1,2).flatten(2),'self_attn.out_proj')
        X=X+fc(F.relu(fc(norm(X,'final_layer_norm'),'fc1')),'fc2')
        q=q[16:,:,ids].float()/8
        bias=f('self_attn.k_proj.bias').reshape(1,12,1,64).float()
        mu=K[:16].float().mean((0,2),keepdim=True).half().float()
        K=K[16:].float()
        z=(q@K.mT).masked_fill(ids[:,None]<idx,-torch.inf).double()
        p=z.softmax(-1)
        values={}
        for name in modes:
            shift={'mean':mu,'bias':bias}.get(name,0.)
            y=(K-shift).transpose(-1,-2).unflatten(-1,(-1,32))
            lo,hi=y.aminmax(dim=-1,keepdim=True)
            l,h=(lo,hi) if name=='assign' else (fp(lo),fp(hi))
            c=((y-l)/((h-l)/3).clamp_min(1e-20)).round().clamp(0,3)
            if name=='both':l,h=lo,hi
            dec=((c*((h-l)/3)+l).flatten(-2).transpose(-1,-2)+shift).bfloat16().float()
            u=((q@(dec-K).mT)*past).double()
            values[name]=((z+u).logsumexp(-1)-z.logsumexp(-1)-(p*u).sum(-1)).mean(-1)*1e3
        values['bmax']=bias.abs().amax(-1).squeeze(2).expand(len(K),-1)
        for j,u in enumerate(torch.stack(list(values.values()),-1).cpu().tolist()):
            for h,nums in enumerate(u):
                logs.append(dict(layer=i,head=h,window=j,**dict(zip(values,nums))))
        g.log(tag,i)
    save(g.D/'opt_extra28.csv',logs)
if __name__=='__main__':run(*sys.argv[1].split('=',1))
