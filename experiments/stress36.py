"""Stress test the most favorable head. Compare all three equal-rate DEFECT allocations."""
import trade32 as T,guard32 as W, long29, math32,time
from trade32 import *
from collections import defaultdict
def stress(x,act,H):
    if not act:return x
    i,side,rule=act
    if rule in ['D16','D32','D64']:
        d=long29.d
        if side=='v':return d.defect_values(x,int(rule[1:]))
        att,X,cs=orig.last
        d.current=i;d.before=prekeys(att,X)[:,:,:x.size(2)].bfloat16();d.rope=cs
        return d.defect_keys(tag,x.size(2),{'D16':4.,'D32':5.,'D64':5.5}[rule])
    if rule=='noGate' and side=='k':
        return W.rec32base(x,(i,side,'Weighted'),H)
    if rule=='MinJoint' and side=='k':
        return W.rec32base(x,(i,side,'MSE'),H)
    z=T.routed(x,(i,side,'Joint'),H)
    if rule=='omit' and i==worst[0]:
        z[:,worst[1]]=W.rec32base(x,(i,side,'sinkK'),H)[:,worst[1]]
    return z
if __name__=='__main__':
    tag,path=sys.argv[1].split('=',1)
    methods=['D16','D32','D64','Joint','MinJoint','noGate','omit']
    W.rec32base=W.rec32
    W.rec32=stress
    for panel in ['Math','Exam']:
        item=Path('measure36')/(tag+'_'+panel+'_kl.csv')
        for _ in range(600):
            if item.exists():break
            time.sleep(3)
        harm=defaultdict(float)
        for z in read(item):
            harm[int(z['layer']),int(z['head'])]+=float(z['Min'])-float(z['Keys'])
        worst=max(harm,key=harm.get)
        print('Omitting',panel,worst,flush=True)
        e.examples=math32.mathdata if panel=='Math' else T.fresh
        W.main(tag,path,panel+'stress36',methods)
        import shutil
        shutil.copy2(tag+'_'+panel+'stress363221_text.csv','measure36/'+tag+'_'+panel+'_stress.csv')
