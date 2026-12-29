"""Fixed payload: trade metadata precision for twice as many independent ranges.
Storage for the refined format: b-bit codes, min and max as E4M3FN per 32.
"""
import kv8 as k
from kv8 import torch,sys,D
def spec(label):
    typ,rule=label.split('_')
    assert rule in ('split','ksplit','vsplit','coarse','wide','fixed')
    b,time,clip,_,_=original(typ+'_raw')
    return b,time,clip,rule if rule!='vsplit' else 'raw',rule if rule!='ksplit' else 'raw'
def endpoints(z,b,clip=1.,fp8=True,fixed=None):
    lo,hi=torch.aminmax(z,dim=-1,keepdim=True)
    lo=lo*clip;hi=hi*clip
    if fp8:
        lo=lo.clamp(-448,448).to(torch.float8_e4m3fn).float()
        hi=hi.clamp(-448,448).to(torch.float8_e4m3fn).float()
    else:lo=lo.half().float();hi=hi.half().float()
    s=(hi-lo)/(2**b-1)
    if fixed is None:c=((z-lo)/s.clamp_min(1.e-20)).round().clamp(0,2**b-1)
    else:
        c=fixed
        mc=c.mean(-1,True);mx=z.mean(-1,True)
        h=c-mc
        sn=((z-mx)*h).sum(-1,True)/h.square().sum(-1,True).clamp_min(1.e-10)
        an=mx-sn*mc
        lo=an.clamp(-448,448).to(torch.float8_e4m3fn).float()
        hi=(an+sn*(2**b-1)).clamp(-448,448).to(torch.float8_e4m3fn).float()
        s=(hi-lo)/(2**b-1)
    return c,s,lo,hi
def parts(x,b,time,clip,method):
    z=k.groups(x,time)
    if method=='raw':
        c,s,a=k.affine(z,b,clip,0)
        return c,s,a,None
    fr=None
    if method=='fixed':fr=k.affine(z,b,clip,0)[0].flatten(-2).unflatten(-1,(-1,32))
    if method!='coarse':z=z.flatten(-2).unflatten(-1,(-1,32))
    return endpoints(z,b,clip,method!='wide',fr)
def recon(x,b,time,clip,method):
    c,s,a,_=parts(x,b,time,clip,method)
    return k.restore(s*c+a,time)
original=k.variant
if __name__=='__main__':
    import fcntl
    k.variant=spec;k.deq=recon
    name,path=sys.argv[1].split('=',1);ds=sys.argv[2]
    labels=sum([k.grid8(a) for a in sys.argv[3:]],[])
    name+='_split'
    with (D/(name+'_kv8_'+ds+'.lock')).open('a') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        k.run(name,path,ds,labels)
