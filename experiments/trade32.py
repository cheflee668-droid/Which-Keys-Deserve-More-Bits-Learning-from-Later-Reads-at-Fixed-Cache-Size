"""Transfer key probability to the precision of its associated value. No appended bytes."""
import guard32 as a,math32,hashlib
from guard32 import *
def levels(v):
    y=v.unflatten(-1,(4,32))
    l,h=y.aminmax(dim=-1,keepdim=True)
    split=y.mean(-1,True)
    left=y<split
    m=lambda z:cast(torch.where(z,y,0.).sum(-1,True)/z.sum(-1,True).clamp_min(1))
    lo,hi=m(left),m(~left)
    # A constant group needs coincident centroids.
    lo=torch.where(left.any(-1,True),lo,hi)
    hi=torch.where((~left).any(-1,True),hi,lo)
    one=(y>(lo+hi)*.5).float()
    two,middle=project(y,cast(.95*l),cast(.95*h))
    L,H=cast(l),cast(h)
    four=((y-L)/((H-L)/15).clamp_min(1.e-20)).round().clamp(0,15)
    options=(torch.where(one.bool(),hi,lo),middle,L+four*((H-L)/15))
    return y,options,((lo,hi,one),(cast(.95*l),cast(.95*h),two),(L,H,four))
def probs(P,q,cs):
    qr=rotprobe(q[:,:,:,:P.size(2)],tuple(z[:,64:65,None,:] for z in cs))
    K=rotate(P.bfloat16(),tuple(z[:,:P.size(2)] for z in cs)).float()
    return probe(qr,K).softmax(-1)
def routes(P,q,cs,v,rule):
    y,choices,meta=levels(v)
    errs=[(y-z).square().mean((-1,-2)).unflatten(-1,(-1,64)) for z in choices]
    if rule=='vRank':
        protect=errs[1];demote=errs[1]
    else:
        w=probs(P,q,cs).square().mean(-2)
        protect=w*(errs[1]-errs[2])
        demote=w*(errs[0]-errs[1]).clamp_min(0)
    high=protect.argsort(dim=-1,descending=True,stable=True).argsort(-1)<3
    low=demote.masked_fill(high,torch.inf).argsort(dim=-1,stable=True).argsort(-1)<7
    flags=(high.long()*2+(~(low|high)).long()).flatten(-2)[...,None,None]
    def select(x):return torch.where(flags==0,x[0],torch.where(flags==1,x[1],x[2]))
    return select(choices).flatten(-2),flags,[select(z) for z in zip(*meta)]
def routed(x,act,H):
    if not act or act[2] not in ('Joint','vRank','vOnly'):return a.rec32base(x,act,H)
    i,side,mode=act
    if side=='k':return a.rec32base(x,(i,side,'sinkK' if mode=='vOnly' else 'Odds'),H)
    att,X,cs=orig.last
    P=prekeys(att,X)[:,:,:x.size(2)]
    out=routes(P,a.query,cs,x@H,mode)[0]
    return (out@H.T).bfloat16().float()
def fresh(m,tag,ds):
    import pro10,string,random
    used={int(row['row']) for row in read(g.D/'pro10_sample.csv')}
    pool=[(i,r) for i,r in enumerate(pro10.rows()) if i not in used and len(r['options'])==10]
    random.Random(32091).shuffle(pool)
    seq=[];buf=[];items=[]
    for i,r in pool:
        s=r['question'].strip()+'\n'+'\n'.join(f'{c}. {o}' for c,o in zip(string.ascii_uppercase,r['options']))+'\nAnswer: '+r['answer']+'\n\n'
        buf+=m.tok.encode(s,add_special_tokens=False).ids
        items.append(str(i))
        if len(buf)<512:continue
        seq.append((torch.tensor(buf[:512]),('exam'+'_'.join(items),len(seq),0)))
        buf=[];items=[]
        if len(seq)==96:break
    assert len(seq)==96
    return [(torch.stack([t for t,_ in seq[j:j+8]]),[u for _,u in seq[j:j+8]]) for j in range(0,96,8)]
if __name__=='__main__':
    tag,path=sys.argv[1].split('=',1)
    corpus=sys.argv[2]
    a.rec32base=a.rec32
    if corpus in ('exam','mathV','storyV'):e.examples={'exam':fresh,'mathV':math32.mathdata,'storyV':stories}[corpus]
    a.rec32=routed
    a.main(tag,path,corpus,sys.argv[3:])
