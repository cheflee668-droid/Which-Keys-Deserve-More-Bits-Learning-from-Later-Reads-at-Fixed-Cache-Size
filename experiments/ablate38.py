from held38 import *
import plan38 as A,pilot38
ref=A.cells
def levels(y,bits):
    if policy=='Outer':
        lo,hi=y.aminmax(dim=-1,keepdim=True)
        l,h=cast(lo),cast(hi)
    else:
        a,b,_,_=ref(y,bits)
        lo,hi=y.aminmax(dim=-1,keepdim=True)
        gap=(hi-lo)*((1-RHO)*.5)
        l=torch.where(bits==1,a,cast(lo+gap))
        h=torch.where(bits==1,b,cast(hi-gap))
    step=(h-l)/((1<<bits)-1)
    c=torch.minimum(((y-l)/step.clamp_min(1.e-20)).round().clamp_min(0),(1<<bits)-1)
    return l,h,c,l+c*step
def replay(x,act,H):
    global policy
    if not act:return x
    i,side,policy=act
    A.cells=levels
    return top(x,(i,side,'Mass'),H)
if __name__=='__main__':
    tag,path=sys.argv[1].split('=',1)
    A.prepare(tag);pilot38.action=replay
    run38(tag,path,held,['Outer','Shrink'],'ablate38')
