"""Single-layer repairs selected exclusively by the calibration excess."""
from focus41 import *
def both(m,tag,ds):
    x=held(m,tag,ds)+math32.mathdata(m,tag,ds)+stories41(m,tag,ds)
    ids=torch.cat([t for t,_ in x])
    examples=[r for _,rows in x for r in rows]
    return [(ids[j:j+8],[(v[0],i,0) for i,v in enumerate(examples[j:j+8],j)]) for j in range(0,len(ids),8)]
if __name__=='__main__':
    tag,path=sys.argv[1].split('=',1)
    prepare40(tag)
    rank=torch.tensor(forecast41.predict(tag)['rank'],device='cuda')[:,None,None]
    for name,f in [('One41',rank==0),('Without41',rank!=0)]:
        A.layouts[name]=torch.where(f,A.layouts['Mass'],A.layouts['Flat'])
        A.schemes[name]=(name,'First')
    run38(tag,path,both,['One41','Without41'],'one41')
    fn=tag+'_one41.csv'
    (g.D/'measure38'/fn).replace(g.D/'measure41'/fn)
