"""Frozen-policy transfer on disjoint streams of MMLU-Pro questions, plus factorial replay."""
import os,sys,time,math,hashlib,csv,string
import torch,triton
import triton.language as tl
from torch.nn import functional as F
import eval18 as e
import pro10 as pro
from mp_short import enc
from pathlib import Path
k=e.k
D=Path(__file__).resolve().parent
def text(r):
    return r['question'].strip()+'\n'+'\n'.join(f'{c}. {o}' for c,o in zip(string.ascii_uppercase,r['options']))
def longdata(m,ds):
    exclude={int(s['item']) for s in k.load(D/'pro10_sample.csv')}
    pool=[a for a in pro.rows() if a['question_id'] not in exclude and len(a['options'])==10 and all((x or '').strip() for x in a['options'])]
    pool.sort(key=lambda a:hashlib.sha256(('unseen20/'+str(a['question_id'])).encode()).digest())
    letters=[enc(m.tok,t) for t in 'ABCDEFGHIJ']
    assert all(len(a)==1 for a in letters)
    letters=[x[0] for x in letters]
    pool=iter(pool);obs=[]
    for i in range(64):
        seq=[];meta=[]
        while len(seq)<6145:
            r=next(pool)
            z=enc(m.tok,text(r)+'\nAnswer:')
            if len(z)>768:continue
            seq+=z
            j=int(r['answer_index'])
            assert r['answer']=='ABCDEFGHIJ'[j]
            if len(seq)<=6144 and len(seq)>64:
                meta.append((len(seq)-1,int(r['question_id']),j))
            seq+=[letters[j]]+enc(m.tok,'\n\n')
        obs.append((torch.tensor([seq[:6145]]),(i,letters,meta)))
    assert len({key for _,(_,_,q) in obs for _,key,_ in q})==sum(len(q) for _,(_,_,q) in obs)
    return obs
def longscore(m,ds,groups,states,label):
    head=m.head();norm=k.weights(m)
    for (ids,(i,letters,meta)),blk in zip(groups,states):
        xx=blk[0].cuda()
        ind=[pos for pos,_,_ in meta]
        w=k.final_logits(xx[ind],m,norm,head)[:,letters].double()
        targets=torch.tensor([j for pos,key,j in meta],device='cuda')
        ok=(w.argmax(-1)==targets)
        errs=F.cross_entropy(w,targets,reduction='none')
        for seg,(a,b) in enumerate([(64,2048),(2048,4096),(4096,6144)]):
            loss=0.
            for j in range(a,b,256):
                t=min(j+256,b)
                logits=k.final_logits(xx[j:t],m,norm,head)
                loss+=F.cross_entropy(logits,ids[0,j+1:t+1].cuda(),reduction='none').double().sum().item()
            loc=[u for u,z in enumerate(ind) if a<=z<b]
            yield dict(source='prostream',item=i,seg=seg,method=label,length=b,labels=b-a,loss=loss/(b-a),match=int(ok[loc].sum()),questions=len(loc),option_sum=float(errs[loc].sum()),ids='|'.join(str(meta[u][1]) for u in loc))
@triton.jit
def _long(Q,K,V,Kc,Vc,O,N,H:tl.constexpr,G:tl.constexpr,D:tl.constexpr,B:tl.constexpr):
    # Each 64-row query block sees all earlier blocks reconstructed and its own BF16 triangle.
    i=tl.program_id(0)
    h=tl.program_id(1)
    r=64*i+tl.arange(0,64)
    d=tl.arange(0,D)
    qidx=(h*N+r[:,None])*D+d[None,:]
    q=tl.load(Q+qidx,mask=r[:,None]<N,other=0.)
    m=tl.full([64],-float("inf"),tl.float32)
    z=tl.zeros([64],tl.float32)
    y=tl.zeros([64,D],tl.float32)
    for j in range(0,64*i+64,B):
        t=j+tl.arange(0,B)
        a=((h//G)*N+t[:,None])*D+d[None,:]
        if j<64*i:
            key=tl.load(Kc+a)
            val=tl.load(Vc+a)
        else:
            key=tl.load(K+a,mask=t[:,None]<N,other=0.)
            val=tl.load(V+a,mask=t[:,None]<N,other=0.)
        p=tl.dot(q,tl.trans(key))*(1.4426950408889634/11.313708498984761)
        p=tl.where(r[:,None]>=t[None,:],p,-float('inf'))
        high=tl.maximum(m,tl.max(p,1))
        b=tl.exp2(m-high)
        a0=tl.exp2(p-high[:,None])
        y=y*b[:,None]+tl.dot(a0.to(tl.bfloat16),val)
        z=z*b+tl.sum(a0,1)
        m=high
    tl.store(O+qidx,(y/z[:,None]).to(tl.bfloat16),mask=r[:,None]<N)
def longatt(q,x,v,xx,vv):
    assert q.size(0)==1 and q.size(-1)==128
    n=q.size(-2);h=q.size(1)
    def pad(t):return F.pad(t,(0,0,0,n-t.size(-2))).contiguous()
    out=torch.empty_like(q,memory_format=torch.contiguous_format)
    _long[(triton.cdiv(n,64),h)](q.contiguous(),x.contiguous(),v.contiguous(),pad(xx),pad(vv),out,n,h,h//x.size(1),128,32,num_warps=4,num_stages=1)
    return out

def attend(q,x,v,label,H,mask):
    n=(x.size(-2)-1)//64*64
    a,b=e.encode(x[:,:,:n],v[:,:,:n],label,H) if label!='ref' else (x[:,:,:n],v[:,:,:n])
    return longatt(q.flatten(1,2).bfloat16(),x.bfloat16(),v.bfloat16(),a.bfloat16(),b.bfloat16()).transpose(1,2)
def check():
    torch.manual_seed(811)
    for h,g,n in [(4,7,257),(8,4,516),(4,7,1024),(4,7,6145)]:
        shape=(1,h,n,128)
        q=torch.randn(1,h*g,n,128,device='cuda',dtype=torch.bfloat16)
        x,v=[torch.randn(shape,device='cuda',dtype=torch.bfloat16) for i in range(2)]
        cut=(n-1)//64*64
        a,b=[torch.randn(1,h,cut,128,device='cuda',dtype=torch.bfloat16) for i in range(2)]
        out=longatt(q,x,v,a,b)
        kk=torch.cat([a,x],2);vv=torch.cat([b,v],2)
        idx=torch.tensor([0,63,64,65,n//2,n-2,n-1],device='cuda')
        z=idx[:,None];j=torch.arange(n,device='cuda')[None]
        mask=torch.cat([j[:,:cut]<z//64*64,(j>=z//64*64)&(j<=z)],1)
        ref=F.scaled_dot_product_attention(q[:,:,idx],kk,vv,attn_mask=mask,enable_gqa=True)
        err=float((out[:,:,idx].float()-ref.float()).norm()/ref.float().norm())
        print('check',n,err,flush=True)
        assert err<.008
def zeros(m,ds):
    def wrapper(m,x):
        return enc(m.tok,'<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\n'+x+'<|im_end|>\n<|im_start|>assistant\n')
    pro.inst=wrapper
    req=k.load(D/'pro10_sample.csv')
    full=pro.rows()
    for z in req:z['q25']=len(pro.prompt(m,full[int(z['row'])]))
    old=k.load
    k.load=lambda f:req if Path(f).name=='pro10_sample.csv' else old(f)
    try:return pro.batch(m,ds)
    finally:k.load=old
def run(tag,path,ds,remark,labels):
    assert tag in ['q25','mis']
    e.name=pro.name=tag;e.using_def=False
    e.layout=e.curves(k.load(D/f'{tag}_curve18.csv'))
    base=e.layout['auto_kl']
    for side,policy in [('k','oursK'),('v','oursV')]:
        e.layout[policy]={key:(value if key[-1]==side else e.layout['auto_gain'][key]) for key,value in base.items()}
    k.Model.layer=e.layer;k.encode=e.encode;k.components=e.comps
    if ds=='stream':
        check();k.score=longscore;k.select=longdata;k.attend=attend;k.mask8=lambda t,d:None
    elif ds=='pro10':
        k.select=pro.batch if tag=='mis' else zeros
        k.score=pro.score
    else:assert ds in ('text','hold')
    k.run(tag+'_'+remark+'20',path,ds,labels)
if __name__=='__main__':
    run(*sys.argv[1].split('=',1),sys.argv[2],sys.argv[3],sys.argv[4:])
