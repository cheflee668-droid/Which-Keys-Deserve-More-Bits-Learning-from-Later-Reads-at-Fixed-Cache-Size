"""Real packed payload and CUDA-graph timings. No decoder weights or scoring needed."""
from replay21 import *
import numpy as np
import gc
def encode(z,plan,H,use5=False):
    groups=[]
    for axis,idx,lam in plan:
        x=z.index_select(1,idx) if len(idx)!=z.size(1) else z
        x=x.float()
        v=g.groups(x@H if axis=='r' else x,axis=='t')
        cl=.95 if axis=='r' else 1.
        if isinstance(lam,int):
            if use5:
                x2=v.unflatten(-1,(2,32))
                aa,bb=torch.aminmax(x2,dim=-1,keepdim=True)
                a,b=[(z*cl).clamp(-57344,57344).to(torch.float8_e5m2).float() for z in (aa,bb)]
                c=((x2-a)/((b-a)/3).clamp_min(1.e-20)).round().clamp(0,3)
            else:c,a,b=g.split(v,cl)
            meta=torch.cat((a,b),-1).to(torch.float8_e5m2 if use5 else torch.float8_e4m3fn)
            c=c.flatten(-2)
        else:
            if lam is None:
                lo,hi=torch.aminmax(v,dim=-1,keepdim=True)
                a=lo*cl;s=((hi-lo)*cl/3).clamp_min(2.**-24)
                c=((v-a)/s).round().clamp(0,3)
            else:c,s,a=g.interp(g.fields(v,cl),lam)
            meta=torch.cat((a,s),-1).half()
        y=c.to(torch.uint8).unflatten(-1,(16,4))
        code=y[...,0]|(y[...,1]<<2)|(y[...,2]<<4)|(y[...,3]<<6)
        groups.append((code.contiguous(),meta.contiguous()))
    return groups
def decode(items,plan,H,t,h):
    whole=None
    for (code,meta),(ax,j,lam) in zip(items,plan):
        c=torch.stack([(code>>(2*i))&3 for i in range(4)],-1).flatten(-2).float()
        a,b=meta.float().unbind(-1)
        if isinstance(lam,int):
            c=c.unflatten(-1,(2,32))
            b=(b-a)/3
        y=c*b.unsqueeze(-1)+a.unsqueeze(-1)
        if isinstance(lam,int):y=y.flatten(-2)
        y=g.restore(y,ax=='t')
        if ax=='r':y=y@H.T
        y=y.bfloat16()
        if len(j)==h:return y
        if whole is None:whole=torch.empty((len(code),h,t,128),device='cuda',dtype=torch.bfloat16)
        whole.index_copy_(1,j,y)
    return whole
def graph(fn):
    for _ in range(3):v=fn()
    torch.cuda.synchronize()
    a=torch.cuda.CUDAGraph()
    with torch.cuda.graph(a):
        v=fn()
    a.replay()
    return a,v
def timeit(a,n):
    start=torch.cuda.Event(enable_timing=True)
    stop=torch.cuda.Event(enable_timing=True)
    for _ in range(3):a.replay()
    start.record()
    for _ in range(n):a.replay()
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop)*1000/n
def build(x,q,H,h,n,A,key,i):
    batch=x.size(1)
    use5=key=='tr5'
    methods=[compile_map(A[key],i,s,h) for s in 'kv']
    w=[]
    for side,plan in enumerate(methods):
        p=[]
        for ax,idx,u in plan:
            if not isinstance(u,int) and torch.all(u==0):u=None
            p.append((ax,idx,u))
        w.append(p)
    buf=[encode(y[:,:,:-64],b,H,use5) for y,b in zip(x,w)]
    mem=sum(v.nbytes+z.nbytes for bs in buf for v,z in bs)
    assert mem==batch*2*h*128*(n-64)*5//16
    def seal():return [encode(y[:,:,-64:],b,H,use5) for y,b in zip(x,w)]
    tail=seal()
    assert sum(v.nbytes+z.nbytes for bs in tail for v,z in bs)==batch*h*128*64*5//8
    def step():
        K,V=[torch.cat((decode(a,b,H,n-64,h),y[:,:,-64:]),2) for a,b,y in zip(buf,w,x)]
        return F.scaled_dot_product_attention(q,K,V,enable_gqa=True)
    for j in range(2):
        for store,y,t0 in [(buf,x[j][:,:,:-64],n-64),(tail,x[j][:,:,-64:],64)]:
            if use5:check=execute(y.float(),('t','r')[j],H,'x').bfloat16()
            else:check=rec(y.float(),methods[j],H).bfloat16()
            dec=decode(store[j],w[j],H,t0,h)
            assert torch.equal(dec,check),(j,key,i,int((dec!=check).sum()))
    a=graph(seal);b=graph(step)
    return a,b,mem,sum(map(len,w)),(x,q,H,w,buf)

from controls24 import execute
def main(tag):
    g.settings()
    np.random.seed(2416);torch.manual_seed(2416)
    A=getplans(read(g.D/(tag+'_cal21.csv')))
    h=max(t[1] for t in A['fit16'])+1
    r={'mis':4,'q25':7,'ll':4,'q14':5}[tag]
    H=k.mix(torch.eye(128,device='cuda'),7)
    for name in ('tr','tr5'):A[name]={z:('t9' if z[2]=='k' else 'r9') for z in A['fit16']}
    layers=max(t[0] for t in A['fit16'])+1
    for batch,n in [(1,8192),(4,2048),(4,8192),(1,2048)]:
        file=g.D/f'{tag}_lat24_{batch}_{n}.csv'
        if file.exists():continue
        records=[]
        for i in range(0,layers,8):
            x=torch.randn(2,batch,h,n,128,device='cuda',dtype=torch.bfloat16)
            q=torch.randn(batch,h*r,1,128,device='cuda',dtype=torch.bfloat16)
            jobs={name:build(x,q,H,h,n,A,name,i) for name in ['two','tr','tr5','fit16']}
            for b in range(5):
                for name in np.random.permutation(list(jobs)):
                    seal,step,mem,groups,_=jobs[name]
                    a=timeit(seal[0],10);y=timeit(step[0],10)
                    records.append(dict(model=tag,n=n,batch=batch,layer=i,repeat=b,method=str(name),heads=h,buckets=groups,packed=mem,tail=batch*64*h*128*4,write_us=a,read_us=y,amortized_us=y+a/64))
            del jobs,seal,step,_,x,q
            gc.collect();torch.cuda.empty_cache()
            g.log(tag,'packed',batch,n,i,len(records),torch.cuda.max_memory_allocated()//1048576)
        k.record(file,records)
    g.log('DONE packed',tag)
if __name__=='__main__':main(sys.argv[1].split('=')[0])
