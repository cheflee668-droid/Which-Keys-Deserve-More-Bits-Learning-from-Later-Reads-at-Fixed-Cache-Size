"""Causal decoder controls. Each method has exactly the same dynamic bytes except half32 (diagnostic)."""
import sys,os,math
import torch
import replay21 as e
from replay21 import g,k,t
from cross21 import crossed
from large_models import rotate
from choose21 import read,pool,train
def endpoints(v,cl,mode,halves=True):
    x=v.unflatten(-1,(2,32)) if halves else v
    lo,hi=torch.aminmax(x,dim=-1,keepdim=True)
    def cast(y):
        y=y*cl
        if mode=='half':return y.half().float()
        if mode=='e5':return y.clamp(-57344,57344).to(torch.float8_e5m2).float()
        a=y.clamp(-448,448).to(torch.float8_e4m3fn).float()
        if mode=='wide':return torch.where(y.abs()>448,y.half().float(),a)
        return a
    a,b=cast(lo),cast(hi)
    s=(b-a)/3
    y=((x-a)/s.clamp_min(1.e-20)).round().clamp(0,3)*s+a
    return y.flatten(-2) if halves else y
def single(v,cl,act):
    if act=='o':
        code,scale,a,_,_=g.fields(v,cl)
        mc=code.mean(-1,True);mx=v.mean(-1,True)
        y=code-mc
        var=y.square().sum(-1,True)
        u=(((v-mx)*y).sum(-1,True)/var.clamp_min(1.e-10)).clamp(2.**-24,65504.).half().float()
        u=torch.where(var>0,u,scale)
        return code*u+(mx-u*mc).half().float()
    if act in 'abcd':
        rate={'a':.7,'b':.8,'c':.9,'d':1.}[act]
        lo,hi=torch.aminmax(v,dim=-1,keepdim=True)
        a=lo*rate;s=((hi-lo)*(rate/3)).clamp_min(2.**-24)
        code=((v-a)/s).round().clamp(0,3)
        return code*s.half().float()+a.half().float()
    if act=='u':return endpoints(v,cl,'half',False)
    return endpoints(v,cl,{'x':'e5','w':'wide','h':'half','9':'e4'}[act])
def restore(y,ax,H):
    u=g.restore(y,ax=='t')
    return (u@H.T if ax=='r' else u).bfloat16().float()
def execute(x,ax,H,act):
    v=g.groups(x@H if ax=='r' else x,ax=='t')
    return restore(single(v,.95 if ax=='r' else 1.,act),ax,H)
original_compile=e.compile_map
original_rec=e.rec
original_comp=e.components
def make(plan,i,side,h):
    if plan is None:return []
    actions=[plan[i,j,side] for j in range(h)]
    if all(a[0]!='p' and a[1].isdigit() for a in actions):return ('base',original_compile(plan,i,side,h))
    return [(a,torch.tensor([j for j,x in enumerate(actions) if x==a],device='cuda')) for a in sorted(set(actions))]
def components(mod,x,cs):
    global last
    last=mod,x,cs
    return original_comp(mod,x,cs)
def rec(x,actions,H):
    if not actions:return x
    if actions[0]=='base':return original_rec(x,actions[1],H)
    out=torch.empty_like(x)
    for a,idx in actions:
        ax,act=a
        u=x.index_select(1,idx) if len(idx)!=x.size(1) else x
        if ax=='p':
            mod,st,cs=last
            n=x.shape[-2]
            y=mod.k_proj(st).reshape(len(st),st.size(1),-1,128)
            if hasattr(mod,'k_norm'):y=mod.k_norm(y)
            z=execute(y[:,:n].transpose(1,2).float(),'t',H,act)
            y=rotate(z.bfloat16(),tuple(v[...,:n,:] for v in cs)).float()
        elif act.isdigit():y=next(g.apply(u,ax,H,[int(act)]))
        else:y=execute(u,ax,H,act)
        if len(idx)==x.size(1):return y
        out.index_copy_(1,idx,y)
    return out
def plans(rows):
    P=crossed(rows)
    fit=P['fit16'];mse=P['mse16']
    P['ref']=None
    for key,ka,va in [('tr','t9','r9'),('tr5','tx','rx'),('rr','r9','r9'),('pre','p9','r9')]:
        P[key]={h:ka if h[2]=='k' else va for h in fit}
    for key,code in [('e5','x'),('wide','w'),('half32','h')]:
        P[key]={h:a[0]+code for h,a in P['split'].items()}
    for key,base,side in [('axisK','axes','k'),('axisV','axes','v')]:
        P[key]={h:P[base][h] if h[2]==side else mse[h] for h in fit}
    for key,side in [('splitK','k'),('splitV','v')]:
        P[key]={h:P['split'][h] if h[2]==side else fit[h] for h in fit}
    # Follow-up intervention motivated by the held-out head decomposition.
    P['rescue']=dict(P['split'])
    if (27,1,'k') in fit:P['rescue'][27,1,'k']=fit[27,1,'k']
    P['olst']={h:'to' if h[2]=='k' else 'ro' for h in fit}
    extra=g.D/(TAG+'_extra24.csv')
    if extra.exists():
        weights=pool(rows,lambda z:train(z,'16'))
        X=read(extra)
        for key,choices in [('more','oabcdx'),('clip','abcd'),('ols','o'),('best5','x'),('plus','oabcd')]:
            P[key]={}
            for h in fit:
                options=[(weights[h][a]['d'+str(d)],a+str(d)) for a in weights[h] for d in range(10)] if key in ['more','plus'] else []
                for a in weights[h]:
                    entry=lookup(X,h,a)
                    options.extend((float(entry['d'+j]),a+j) for j in choices)
                P[key][h]=min(options)[1]
    return P
def lookup(table,h,a):
    global memo
    if memo[0] is not table:
        memo=(table,{(int(r['layer']),int(r['head']),r['side'],r['axis']):r for r in table if r['source']=='wiki'})
    return memo[1][*h,a]
memo=(None,None)
TAG=''
def setup(name):
    global TAG
    TAG=name
    e.compile_map=make;e.components=components;e.rec=rec;e.getplans=plans
if __name__=='__main__':
    tag,path=sys.argv[1].split('=',1)
    setup(tag)
    e.run(tag,path,sys.argv[2],sys.argv[3],sys.argv[4:])
