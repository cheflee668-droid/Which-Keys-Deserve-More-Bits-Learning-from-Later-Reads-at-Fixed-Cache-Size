"""Fit upstream codebooks and run the same three adaptations on the additional checkpoints."""
import sys,os
from model21 import Standard,components
import fit18 as upstream
import def21
e=def21.e
def pre(att,x,m):
    b,t=x.shape[:2];d=m.d
    q=att.q_proj(x).view(b,t,m.h*m.g,d)
    k=att.k_proj(x).view(b,t,m.h,d)
    if hasattr(att,'q_norm'):q,k=att.q_norm(q),att.k_norm(k)
    return q.reshape(b,t,m.h,m.g,d),k
if __name__=='__main__':
    tag,path=sys.argv[1].split('=',1)
    upstream.Model=Standard
    upstream.raw=pre
    if 'fit' in sys.argv:
        upstream.torch.set_num_threads(3)
        upstream.torch.cuda.set_per_process_memory_fraction(float(os.environ['CAP']))
        upstream.fit(tag,path)
    if 'eval' in sys.argv:
        e.k.Model=Standard
        e.nativecomp=components
        e.load18=lambda path:{}
        e.go(tag,path,'text/def21_',['def64','def32','def16'])

