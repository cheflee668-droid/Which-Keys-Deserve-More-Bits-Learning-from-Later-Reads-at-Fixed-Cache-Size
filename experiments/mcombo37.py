"""Keep fitted DEFECT keys at 2.5 bits and change only the value codec."""
import trade32 as T,guard32 as W, long29, math32,time
from trade32 import *
from collections import defaultdict
def hybrid(x,act,H):
    if not act:return x
    i,side,rule=act
    if side=='v':
        if rule=='D32':return long29.d.defect_values(x,32)
        if rule=='D32fixed':return value(x,'F',H)
        return T.routed(x,(i,side,'Joint'),H)
    att,X,cs=orig.last
    d=long29.d
    d.current=i;d.before=prekeys(att,X)[:,:,:x.size(2)].bfloat16();d.rope=cs
    return d.defect_keys(tag,x.size(2),5.)
if __name__=='__main__':
    tag,path=sys.argv[1].split('=',1)
    methods=['D32','D32fixed','D32mixed']
    W.rec32base=W.rec32
    W.rec32=hybrid
    long29.setup(tag)
    for panel in ['Exam']:
        e.examples=math32.mathdata if panel=='Math' else T.fresh
        W.main(tag,path,panel+'combo37',methods)
        import shutil
        shutil.copy2(tag+'_'+panel+'combo373221_text.csv','measure37/'+tag+'_'+panel+'_combo.csv')
