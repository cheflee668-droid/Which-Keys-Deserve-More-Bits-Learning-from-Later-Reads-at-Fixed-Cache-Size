"""Packed time-key / rotated-value baseline. Fuse 64-token unpacking, attention and partial reduction."""
import triton
import triton.language as tl
import latency24 as L
from latency24 import torch,F,k,g,np,sys,gc
@triton.jit
def _partial(Q,KC,KM,VC,VM,LUT,R,CT,KT,VT,O,LSE,N:tl.constexpr,G:tl.constexpr,CENTER:tl.constexpr):
    b=tl.program_id(0)
    p=tl.program_id(1)
    d=tl.arange(0,128)
    i=tl.arange(0,64)
    j=tl.arange(0,16)
    qr=tl.load(Q+(b*G+j[:,None])*128+d[None,:],mask=j[:,None]<G,other=0.)
    if p==N:
        where=(b*64+i[:,None])*128+d[None,:]
        x=tl.load(KT+where)
        y=tl.load(VT+where)
    else:
        base=(b*128+d[None,:])*N+p
        code=(tl.load(KC+base*16+i[:,None]//4).to(tl.int32)>>(2*(i[:,None]%4)))&3
        off=base*4+(i[:,None]//32)*2
        a=tl.load(LUT+tl.load(KM+off).to(tl.int32))
        h=tl.load(LUT+tl.load(KM+off+1).to(tl.int32))
        val=a+code*((h-a)*(1./3.))
        if CENTER:
            val+=tl.load(CT+b*128+d)[None,:]
        x=val.to(tl.bfloat16)
        idx=((b*N+p)*64+i[:,None])*128+d[None,:]
        vbits=(tl.load(VC+idx//4).to(tl.int32)>>(2*(d[None,:]%4)))&3
        vo=(idx//32)*2
        va=tl.load(LUT+tl.load(VM+vo).to(tl.int32))
        vz=tl.load(LUT+tl.load(VM+vo+1).to(tl.int32))
        vv=va+vbits*((vz-va)*(1./3.))
        y=vv.to(tl.bfloat16)
    scores=tl.dot(qr,tl.trans(x))*0.12751743082459868
    m=tl.max(scores,axis=1)
    probs=tl.exp2(scores-m[:,None])
    denom=tl.sum(probs,axis=1)
    z=tl.dot(probs.to(tl.bfloat16),y)/denom[:,None]
    index=(b*G+j)*(N+1)+p
    tl.store(O+index[:,None]*128+d[None,:],z,mask=j[:,None]<G)
    tl.store(LSE+index,m+tl.log2(denom),mask=j<G)
@triton.jit
def _reduce(O,LSE,Out,Tail,T:tl.constexpr):
    a=tl.program_id(0)
    t=tl.arange(0,T)
    d=tl.arange(0,128)
    h=tl.load(LSE+a*T+t)
    prob=tl.exp2(h-tl.max(h,axis=0))
    vals=tl.load(O+(a*T+t[:,None])*128+d[None,:])
    denom=tl.sum(prob,axis=0)
    pre=tl.where(t==T-1,0.,prob)
    tail=tl.where(t==T-1,prob,0.)
    tl.store(Out+a*128+d,tl.sum(pre[:,None]*vals,axis=0)/denom)
    tl.store(Tail+a*128+d,tl.sum(tail[:,None]*vals,axis=0)/denom)
def main(tag):
    g.settings()
    torch.manual_seed(923);np.random.seed(923)
    H=k.mix(torch.eye(128,device='cuda'),7)
    h,G={'q25':(4,7),'mis':(8,4),'ll':(8,4),'q14':(8,5)}[tag]
    lut=torch.arange(256,device='cuda').byte().view(torch.float8_e4m3fn).float()
    center=torch.load(g.D/(tag+'_static24.pt'),map_location='cpu',weights_only=True).cuda().float()
    for B,T in [(1,2048),(1,8192),(4,2048),(4,8192)]:
        dest=g.D/f'{tag}_fast24_{B}_{T}.csv'
        if dest.exists():continue
        rows=[]
        for i in range(0,len(center),8):
            for use in [False,True]:
                K,V=torch.randn(2,B,h,T,128,device='cuda',dtype=torch.bfloat16)
                q=torch.randn(B,h*G,1,128,device='cuda',dtype=torch.bfloat16)
                mu=center[i].repeat(B,1,1).contiguous() if use else torch.zeros((B,h,128),device='cuda')
                kp=[('t',torch.arange(h,device='cuda'),9)]
                vp=[('r',torch.arange(h,device='cuda'),9)]
                def pack(v,w):return L.encode(v.float()-mu[:,:,None,:] if use else v,kp,H),L.encode(w,vp,H)
                kt=K[:,:,-64:].contiguous();vt=V[:,:,-64:].contiguous()
                pref=pack(K[:,:,:-64],V[:,:,:-64])
                [(kc,km)],[(vc,vm)]=pref
                km=km.view(torch.uint8);vm=vm.view(torch.uint8)
                assert kc.nbytes+km.nbytes+vc.nbytes+vm.nbytes==B*h*(T-64)*128*5//8
                def seal():return pack(kt,vt)
                def explicit():
                    z,s=pref
                    if not use:x=L.decode(z,kp,H,T-64,h)
                    else:
                        code,meta=z[0]
                        u=torch.stack([(code>>(2*j))&3 for j in range(4)],-1).flatten(-2).float().unflatten(-1,(2,32))
                        a,b=meta.float().unbind(-1)
                        y=u*((b-a)/3).unsqueeze(-1)+a.unsqueeze(-1)
                        x=(g.restore(y.flatten(-2),True)+mu[:,:,None]).bfloat16()
                    y=L.decode(s,vp,H,T-64,h)
                    return F.scaled_dot_product_attention(q,torch.cat((x,kt),2),torch.cat((y,vt),2),enable_gqa=True)
                N=T//64-1
                def fused():
                    tmp=torch.empty((B*h*G,N+1,128),device='cuda')
                    lse=torch.empty((B*h*G,N+1),device='cuda')
                    out=torch.empty_like(q,dtype=torch.float32)
                    tail=torch.empty_like(out)
                    _partial[(B*h,N+1)](q,kc,km,vc,vm,lut,H,mu,kt,vt,tmp,lse,N,G,use,num_warps=4,num_stages=1,enable_fp_fusion=False)
                    _reduce[(B*h*G,)](tmp,lse,out,tail,N+1)
                    return (out.flatten(0,2)@H.T+tail.flatten(0,2)).view_as(q).bfloat16()
                reference=explicit().float()
                observed=fused().float()
                relative=float((observed-reference).norm()/reference.norm())
                diff=(observed-reference).abs().max().item()
                g.log('check',tag,B,T,i,use,relative,diff)
                assert relative<.015 and diff<.01
                jobs={name:L.graph(f) for name,f in [('seal',seal),('materialize',explicit),('fused',fused)]}
                for repeat in range(7):
                    times={n:L.timeit(jobs[n][0],20) for n in np.random.permutation(list(jobs))}
                    rows.append(dict(layer=i,center=int(use),batch=B,n=T,repeat=repeat,relative_error=relative,max_error=diff,**times))
                del jobs,pref
                gc.collect();torch.cuda.empty_cache()
        k.record(dest,rows)
        g.log('saved packed',tag,B,T)
    g.log('DONE',tag)
if __name__=='__main__':main(sys.argv[1].split('=')[0])
