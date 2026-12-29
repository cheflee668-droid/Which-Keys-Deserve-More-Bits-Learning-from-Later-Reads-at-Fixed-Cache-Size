"""Rank by measured uniform two-bit MSE. The quota is either independent or matched to Paired."""
from held38 import *
import plan38 as A
def ranked(tag):
    data=read(g.D/'measure38'/f'{tag}_layout.csv')
    raw=np.array([float(x['two']) for x in data if x['rule']=='Raw']).reshape(-1,128)
    order=raw.argsort(axis=1,kind='stable').argsort(axis=1)
    for budget,rule in [('Raw','Rank'),('Mass','Matched')]:
        bits=A.layouts[budget]
        n=(bits.cpu().numpy().reshape(-1,128)==3).sum(1,keepdims=True)
        plan=np.where(order<n,1,np.where(order>=128-n,3,2))
        assert (plan.sum(1)==256).all()
        A.layouts[rule]=torch.tensor(plan,dtype=bits.dtype,device=bits.device).reshape_as(bits)
        A.schemes[rule]=(rule,'First')
if __name__=='__main__':
    tag,path=sys.argv[1].split('=',1)
    prepare(tag);ranked(tag)
    run38(tag,path,held,['Rank','Matched'],'order38')
