"""Preserve the group mean and centered length. This is an exploratory follow-up to LS."""
import kv8 as k
from kv8 import torch,sys,D
def moment(x,b,clip=1.,fit=0):
    c,s,a=old(x,b,clip,0)
    if fit==0:return c,s,a
    m=x.mean(-1,True);mc=c.mean(-1,True)
    vx=(x-m).square().sum(-1,True)
    vc=(c-mc).square().sum(-1,True)
    sn=(vx/vc.clamp_min(1.e-10)).sqrt().clamp(2**-24,65504.).half().float()
    sn=torch.where(vc>0,sn,s)
    an=(m-sn*mc).half().float()
    return c,sn,an
def variant(label):
    typ,f=label.split('_')
    return original(typ+'_'+dict(nk='k',nv='v',nkv='kv')[f])
old=k.affine;original=k.variant
k.variant=variant;k.affine=moment
if __name__=='__main__':
    import fcntl
    name,path=sys.argv[1].split('=',1);ds=sys.argv[2]
    labels=sum([k.grid8(a) for a in sys.argv[3:]],[])
    name+='_moment'
    with (D/(name+'_kv8_'+ds+'.lock')).open('a') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        k.run(name,path,ds,labels)
