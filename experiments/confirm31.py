'''Transfer to unique TinyStories documents. One reset per story.'''
import gzip,hashlib
import sweep31 as a
from sweep31 import *
def stories(m,tag,ds):
    seq=[]
    doc=gzip.decompress((g.D/'Tiny1600.txt.gz').read_bytes()).decode().split('<|endoftext|>')
    for j,text in enumerate(doc):
        ids=m.tok.encode(text.strip(),add_special_tokens=False).ids
        if len(ids)<192:continue
        seq.append((torch.tensor(ids[:192]),('story',j,0)))
        if len(seq)==128:break
    assert len(seq)==128
    return [(torch.stack([t for t,_ in seq[j:j+16]]),[u for _,u in seq[j:j+16]]) for j in range(0,128,16)]
def docapply(x,act,H):
    if not act:return x
    i,side,mode=act
    if side=='v' and mode[0]=='M':
        y=(x@H).unflatten(-1,(-1,32))
        t=RHO if mode=='M79' else int(mode[1:])/100.
        l,h=y.aminmax(dim=-1,keepdim=True)
        pad=(h-l)*(.5*(1-t))
        return (labels(y,cast(l+pad),cast(h-pad))[1].flatten(-2)@H.T).bfloat16().float()
    return apply(x,act,H)
if __name__=='__main__':
    e.examples=stories
    a.apply=docapply
    a.run31(*sys.argv[1].split('=',1),['F','B79','B95','I79','I95','O95','V100','V79','V95','M79','M95','NF','ref'],'confirm31')
