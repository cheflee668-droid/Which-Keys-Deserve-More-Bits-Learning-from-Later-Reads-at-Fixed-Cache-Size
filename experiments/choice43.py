"""Same 280 graded requests. Recompute Paired as an identity check."""
from space39 import *
import read43
def study43(tag,path):
    g.settings()
    A.prepare(tag)
    layouts=read43.load(tag)
    keys=['Head2','Layer2','Pool2','LongHead2','LongPool2','RawPool2','FlatPool2']
    methods=['Mass']+keys
    for key in keys:
        A.layouts[key]=layouts[key]
        A.schemes[key]=(key,'First')
    old=e.examples
    ex.original=(lambda m,tag,ds:old(m,'q25' if tag=='mini' else tag,ds))
    W.rec32base=basewrite
    W.tag0=tag
    e.Standard=Checkpoint;e.compile_map=configure;e.rec=dispatch;e.components=capture32
    e.getplans=lambda r:{x:x for x in methods}
    e.read=lambda f:read(f) if f.exists() else []
    e.examples=ex.subset;pro10.score=score if tag=='ll' else ex.score
    e.run(tag,path,'pro10','scope43',methods)
    tmp=g.D/'measure43'/(tag+'_choice43.part')
    shutil.copy2(g.D/(tag+'_scope4321_pro10.csv'),tmp)
    tmp.replace(tmp.with_suffix('.csv'))
    print('DONE',tag)
if __name__=='__main__':study43(*sys.argv[1].split('=',1))
