from origin25 import *
import origin25 as orig
from codec29 import choose,grouped,restored,selfcheck
seen=set()
def decode(x,a,H):
    if not a or a[1]=='v':return orig.decode(x,a,H)
    i,_,mode=a
    att,X,cs=orig.last
    n=x.size(2)
    P=prekeys(att,X)[:,:,:n]
    bias=att.k_proj.bias
    mu=orig.static[i,1] if bias is None else bias.view(-1,128).float()
    m=mu[None,:,None,None,:].expand(1,-1,1,2,128).flatten(-2).unsqueeze(-1)
    kind,count=mode.split('_')
    Y=grouped(P)
    z,mask=choose(Y,m,kind,int(count),mode not in seen)
    if mode not in seen:
        assert torch.equal(restored(Y),P)
        seen.add(mode)
    return rotate(restored(z).bfloat16(),tuple(v[:,:n] for v in cs)).float()
def run(tag,path,ds,methods):
    orig.static=torch.load(g.D/f'{tag}_const25.pt',weights_only=True,map_location='cpu').float().cuda()
    e.Standard=Checkpoint;e.compile_map=configure;e.rec=decode;e.components=capture
    e.getplans=lambda r:{k:k for k in methods}
    e.read=lambda x:read(x) if x.exists() else []
    e.run(tag,path,ds,os.getenv('TITLE29','adaptive29'),methods)
if __name__=='__main__':
    selfcheck()
    run(*sys.argv[1].split('=',1),sys.argv[2],sys.argv[3:])
