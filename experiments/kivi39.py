# Pinned upstream KIVI Triton code (fetched separately). Only the common reader/closure schedule changes.
import torch,hashlib
from pathlib import Path
assert hashlib.sha256((Path(__file__).resolve().parent/'public39/new_pack.py').read_bytes()).hexdigest()=='3678af0e34a0ba18e5d80a4128acf11d4070667c800a15540a16d07253a4f75e'
from public39.new_pack import triton_quantize_and_pack_along_last_dim as pack
def encode(x,key):
    z=(x.transpose(-2,-1) if key else x).contiguous().half()
    assert z.shape[-1]%64==0
    # Upstream tiles the first dimension in multiples of 128. Pad the rows for short V.
    n=z.shape[-2]
    if n%128:z=torch.nn.functional.pad(z,(0,0,0,128-n%128))
    words,s,l=pack(z,64,2)
    assert sum(t.numel()*t.element_size() for t in (words,s,l))*64==20*z.numel()
    labels=((words[...,None]>>(2*torch.arange(16,device=z.device,dtype=torch.int32)))&3).flatten(-2)
    y=(labels.unflatten(-1,(-1,64)).float()*s[...,None]+l[...,None]).flatten(-2)[...,:n,:]
    return y.transpose(-2,-1) if key else y
def action(x,act,H):
    return encode(x,act[1]=='k')
if __name__=='__main__':
    import sys,shutil,held38 as t,pilot38 as u
    tag,path=sys.argv[1].split('=',1)
    for kest in (False,True):
        x=torch.randn(2,2,448,128,device='cuda').half()
        y=encode(x,kest)
        z=(x.transpose(-2,-1) if kest else x).unflatten(-1,(-1,64))
        a,b=z.aminmax(dim=-1,keepdim=True)
        s=(b-a)/3
        ref=(((z-a)/s).round().clamp(0,3).float()*s+a).flatten(-2)
        assert torch.equal(ref,y.transpose(-2,-1) if kest else y)
    print('unpack verified',flush=True)
    for study,examples in [('kexam',t.held),('kmath',t.math32.mathdata)]:
        u.action=action
        t.run38(tag,path,examples,['KIVI'],study+'39')
        obj=Path('measure38')/(tag+'_'+study+'39.csv')
        shutil.copy2(obj,Path('measure39')/obj.name)
