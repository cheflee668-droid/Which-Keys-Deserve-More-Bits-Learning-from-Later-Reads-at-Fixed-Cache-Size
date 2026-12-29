# Separate allocator high water from serialized bytes. Run in a fresh Python process.
from write39 import *
import triton
import triton.language as tl
import pack38 as pk
@triton.jit
def _values(V,H,LUT,C,M):
    i=tl.program_id(0)
    r=i*16+tl.arange(0,16)
    d=tl.arange(0,128)
    x=tl.load(V+r[:,None]*128+d[None,:])
    h=tl.load(H+d[:,None]*128+d[None,:])
    z=tl.dot(x,h,input_precision='ieee')
    y=tl.reshape(z,(64,32))
    lo=pk._e4(tl.min(y,axis=1)*.95)
    hi=pk._e4(tl.max(y,axis=1)*.95)
    a=tl.load(LUT+lo)
    b=tl.load(LUT+hi)
    step=tl.maximum(tl.div_rn(b-a,3.),1.e-20)
    q=pk._round(tl.minimum(tl.maximum(tl.div_rn(y-a[:,None],step[:,None]),0.),3.))
    ix=i*64+tl.arange(0,64)
    tl.store(M+ix*2,lo)
    tl.store(M+ix*2+1,hi)
    w=tl.sum(tl.reshape(q,(64,8,4))<<(2*tl.arange(0,4))[None,None,:],2)
    tl.store(C+ix[:,None]*8+tl.arange(0,8)[None,:],w)
def tight(v,h,lut):
    shape=(*v.shape[:-1],2)
    c=v.new_empty((*shape,16),dtype=torch.uint8)
    m=v.new_empty((*shape,4),dtype=torch.uint8)
    _values[(v.numel()//2048,)](v.contiguous(),h.contiguous(),lut,c,m,num_warps=4,enable_fp_fusion=False)
    return c,m
@torch.inference_mode()
def test(tag,path):
    g.settings();m=Checkpoint(path);H=k.matrix(m)
    ids=m.ids('validation',512,1,0)
    X=m.param(m.root+'embed_tokens.weight')[ids].bfloat16().cuda()
    pos,cs=m.position(X)
    i=m.cfg.num_hidden_layers//2
    for t in range(i+1):
        l=m.layer(t)
        if t<i:X=l(X,position_ids=pos,position_embeddings=cs);del l
    att=l.self_attn;U=l.input_layernorm(X)
    q,kk,vv,_=components(att,U,cs);P=prekeys(att,U)
    b=A.shift0(P,att).contiguous()
    links=pairmap(A.loadplan(tag)['Mass'][i])
    lut=torch.arange(256,device='cuda').byte().view(torch.float8_e4m3fn).float()
    plan=[('r',torch.arange(m.h,device='cuda'),9)]
    err=0;num=0
    for start in range(0,512,64):
        V=vv[:,:,start:start+64].float().contiguous()
        zs=tight(V,H,lut);ys=L.encode(V,plan,H)[0]
        for a,z in zip(zs,ys):
            c=z.contiguous().view(torch.uint8);err+=int((a.flatten()!=c.flatten()).sum());num+=a.numel()
    p=P[:,:,64:128].contiguous();V=vv[:,:,64:128].float().contiguous()
    K=kk[:,:,64:128].bfloat16().contiguous()
    z=V@H
    def run(mode):
        if mode=='KIVI':return [*kivi39.pack(K.transpose(-2,-1).contiguous().half(),64,2),*kivi39.pack(V.half(),64,2)]
        if mode=='GEMM':return [V@H]
        if mode=='Value':return L.encode(V,plan,H)[0]
        key=fast(p,b,links,lut,True)
        if mode=='Key':return [key]
        if mode=='Tight':return [key,*tight(V,H,lut)]
        return [key,*L.encode(V,plan,H)[0]]
    rows=[]
    for mode in ['KIVI','Key','GEMM','Value','Mass','Tight']:
        s=torch.cuda.Stream();s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(4):run(mode)
            torch.cuda.synchronize()
            for repeat in range(3):
                before=torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                result=run(mode)
                torch.cuda.synchronize()
                peak=torch.cuda.max_memory_allocated()-before
                live=torch.cuda.memory_allocated()-before
                bytes0=sum(t.nbytes for t in result);del result
                after=torch.cuda.memory_allocated()-before
                rows.append(dict(model=tag,layer=i,mode=mode,repeat=repeat,before=before,peak=peak,live=live,after=after,bytes=bytes0,mismatched_value_bytes=err,checked_value_bytes=num))
            print(tag,mode,rows[-1],flush=True)
    save(g.D/'measure42'/f'{tag}_peak42.csv',rows)
if __name__=='__main__':test(*sys.argv[1].split('=',1))
