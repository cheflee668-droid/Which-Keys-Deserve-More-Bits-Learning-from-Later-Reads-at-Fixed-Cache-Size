"""Independent interventions on the representation of temporal K. Dynamic bytes: 20 per 64."""
import sys,os,math,csv,json,torch
from pathlib import Path
from model21 import Standard,components
from gap_fit import Qwen2DecoderLayer,Qwen2RotaryEmbedding,AutoConfig,Tokenizer,safe_open
from large_models import rotate
import replay21 as e
from replay21 import g,k,t
from choose21 import read
from torch.nn import functional as F
class Checkpoint(Standard):
    def __init__(self,path):
        f=Path(path)/'model.safetensors'
        if not f.exists():
            super().__init__(path)
            return
        self.path=Path(path)
        c=AutoConfig.from_pretrained(path,local_files_only=True,trust_remote_code=False)
        assert c.model_type=='qwen2'
        self.cfg=c;self.hybrid=False;self.root='model.'
        self.cfg._attn_implementation='sdpa'
        self.d=c.hidden_size//c.num_attention_heads
        self.h=c.num_key_value_heads;self.g=c.num_attention_heads//self.h
        self.depth=int(math.log2(self.d));self.Layer=Qwen2DecoderLayer
        self.rope=Qwen2RotaryEmbedding(c).cuda()
        self.cache={}
        with safe_open(str(f),framework='pt',device='cpu') as handle:self.idx={s:f.name for s in handle.keys()}
        self.tok=Tokenizer.from_file(str(self.path/'tokenizer.json'))
def fp(x):
    return x.clamp(-448,448).to(torch.float8_e4m3fn).float()
def quant(x,kind):
    y=x.transpose(-1,-2).unflatten(-1,(-1,2,32))
    a,b=y.aminmax(dim=-1,keepdim=True)
    if kind=='step':
        s=fp((b-a)/3);a=fp(a)
    elif kind=='mx':
        # One signed exponent for four signed six-bit endpoints. 8 + 4*6 = 32.
        step=torch.exp2(torch.ceil(torch.log2((y.abs().amax((-1,-2),keepdim=True)/31).clamp_min(2.**-100))))
        a,b=[(u/step).round().clamp(-31,31)*step for u in (a,b)]
        s=(b-a)/3
    elif isinstance(kind,torch.Tensor):
        step=kind[None,...,None,None,None]
        a,b=[(u/step).round().clamp(-127,127)*step for u in (a,b)]
        s=(b-a)/3
    else:
        a=fp(a);b=fp(b);s=(b-a)/3
    c=((y-a)/s.clamp_min(1.e-20)).round().clamp(0,3)
    return (c*s+a).flatten(-3).transpose(-1,-2)
def prekeys(att,x):
    z=att.k_proj(x).view(len(x),x.shape[1],-1,128)
    if hasattr(att,'k_norm'):z=att.k_norm(z)
    return z.transpose(1,2).float()
def origin(method,K,pre,cs,stats):
    mu,p0,bias,other,step=stats
    z=lambda w:w[None,:,None]
    cs=tuple(v[...,:K.size(2),:] for v in cs)
    if method in ('pre','preC','preB'):
        a=z(p0) if method=='preC' else z(bias) if method=='preB' else 0.
        out=rotate((quant(pre-a,'end')+a).bfloat16(),cs)
    else:
        if method in ('center','cstep'):a=z(mu)
        elif method=='bias':a=rotate(z(bias).expand(-1,-1,K.shape[2],-1),cs)
        elif method=='other':a=z(other)
        elif method=='rot':a=rotate(z(p0).expand(-1,-1,K.shape[2],-1),cs)
        else:a=0.
        fmt=step if method=='int' else 'step' if method=='cstep' else method
        out=quant(K-a,fmt)+a
    return out.bfloat16().float()
def save(path,data):
    tmp=path.with_suffix('.part')
    k.record(tmp,data);tmp.replace(path)
@torch.inference_mode()
def measure(tag,path):
    g.settings()
    m=Checkpoint(path);assert m.d==128
    E=m.param(m.root+'embed_tokens.weight')
    B=2
    src=[('wiki',m.ids('validation',2048,16,12288)),('heldwiki',m.ids('test',32768,6,0)[:,2048:4096]),('heldgsm',m.ids('worked',32768,6,0)[:,2048:4096])]
    batches=[(s,E[b].bfloat16()) for s,x in src for b in x.split(B)]
    pos,cs=m.position(batches[0][1][:1].cuda())
    out=[];constants=[]
    ids=torch.arange(95,2048,32,device='cuda')
    idx=torch.arange(2048,device='cuda')[None]
    past=ids[:,None]//64*64>idx
    for i in range(m.cfg.num_hidden_layers):
        layer=m.layer(i);att=layer.self_attn
        bias=att.k_proj.bias
        has=bias is not None
        if has:assert not hasattr(att,'k_norm')
        b=bias.view(-1,128).float() if has else torch.zeros((m.h,128),device='cuda')
        allx=[]
        for ds,host in batches:
            X=host.cuda()
            u=layer.input_layernorm(X)
            q,K,V,_=components(att,u,cs)
            pk=prekeys(att,u)
            allx.append((ds,q[...,95::32,:].contiguous(),K.contiguous(),pk.contiguous()))
            host.copy_(layer(X,position_ids=pos,position_embeddings=cs))
        mu=torch.stack([K.mean((0,2)) for ds,q,K,pre in allx if ds=='wiki']).mean(0).half().float()
        p0=torch.stack([pre.mean((0,2)) for ds,q,K,pre in allx if ds=='wiki']).mean(0).half().float()
        scale=(torch.stack([K.abs().amax((0,2)) for ds,q,K,pre in allx if ds=='wiki']).amax(0)/127).clamp_min(2**-24).half().float()
        meanbias=rotate(b[None,:,None].expand(-1,-1,2048,-1),cs).mean((0,2))
        other=(mu-meanbias).half().float()
        st=torch.stack([mu,p0,b,other,scale])
        constants.append(st.cpu())
        methods=['raw','center','step','cstep','int','mx','pre','preC','rot']
        if has:methods+=['bias','other','preB']
        for slot,(ds,q,K,pre) in enumerate(allx):
            Q=q*128**-.5
            z=(Q@K.mT.unsqueeze(2)).masked_fill(ids[:,None]<idx,-torch.inf)
            p=z.softmax(-1);base=z.logsumexp(-1)
            red=lambda x:x.double().flatten(2).sum(-1)
            values={}
            bz=z.unflatten(-1,(-1,64)).logsumexp(-1)
            mass=p.unflatten(-1,(-1,64)).sum(-1)
            for mode in methods:
                if ds=='wiki' and mode not in ['raw','center','pre','preC']:continue
                y=origin(mode,K,pre,cs,st)
                u=(Q@(y-K).mT.unsqueeze(2))*past
                l=z+u
                D=l.logsumexp(-1)-base
                values['D'+mode]=red(D-(p*u).sum(-1))
                if ds!='wiki':
                    delta=(l.unflatten(-1,(-1,64)).logsumexp(-1)-bz).nan_to_num(0.)
                    values['M'+mode]=red(D-(mass*delta).sum(-1))
            if slot==0:
                stats=dict(bmax=b.abs().amax(-1),mmax=mu.abs().amax(-1),norm=mu.square().sum(-1),postbias=meanbias.square().sum(-1),premean=p0.square().sum(-1),biasnorm=b.square().sum(-1),presq=(p0-b).square().sum(-1),rest=(mu-meanbias).square().sum(-1),q_bias=float(att.q_proj.bias is not None)*torch.ones_like(mu[:,0]),v_bias=float(att.v_proj.bias is not None)*torch.ones_like(mu[:,0]))
                static=torch.stack(list(stats.values()),-1).cpu().tolist()
            batch=torch.stack(list(values.values()),-1).cpu().tolist()
            for n,heads in enumerate(batch):
                for h,vals in enumerate(heads):
                    out.append(dict(layer=i,head=h,source=ds,seg=slot*B+n,rows=62*m.g,hasbias=int(has),normq=int(hasattr(att,'q_norm')),**dict(zip(stats,static[h])),**dict(zip(values,vals))))
        del allx,layer,att,bias
        if i%5==0:g.log('local',tag,i,torch.cuda.max_memory_allocated()//1048576)
    target=g.D/f'{tag}_const25.pt'
    torch.save(torch.stack(constants),target)
    names=sorted({x for r in out for x in r})
    save(g.D/(tag+'_mechanism25.csv'),[{x:r.get(x,'') for x in names} for r in out])
    g.log('DONE native',tag,len(out))
def configure(plan,i,side,h):
    if plan is None:return []
    return i,side,plan
def capture(mod,X,cs):
    global last
    last=mod,X,cs
    return components(mod,X,cs)
def decode(x,a,H):
    if not a:return x
    i,side,mode=a
    if side=='v':return next(g.apply(x,'r',H,[9]))
    att,X,cs=last
    pre=prekeys(att,X)[:,:,:x.size(2)] if mode.startswith('pre') else None
    return origin(mode,x,pre,cs,static[i])
@torch.inference_mode()
def downstream(tag,path,ds,methods):
    global static
    static=torch.load(g.D/f'{tag}_const25.pt',weights_only=True,map_location='cpu').float().cuda()
    e.Standard=Checkpoint
    e.compile_map=configure;e.rec=decode;e.components=capture
    e.getplans=lambda rows:{n:n for n in methods}
    e.read=lambda f:read(f) if f.exists() else []
    e.run(tag,path,ds,'compare25',methods)
if __name__=='__main__':
    tag,path=sys.argv[1].split('=',1)
    mode=sys.argv[2]
    if mode in ['collect','both']:measure(tag,path)
    if mode!='collect':
        torch.cuda.empty_cache()
        downstream(tag,path,'text' if mode=='both' else mode,sys.argv[3:])