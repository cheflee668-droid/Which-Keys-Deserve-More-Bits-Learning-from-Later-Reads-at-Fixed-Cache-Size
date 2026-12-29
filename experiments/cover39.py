"""Run identical BF16 paths and matched-budget controls on the original packed texts."""
from held38 import *
import exam37 as ex,plan38 as A,pilot38,pro10
def dispatch(x,act,H):
    if not act:return x
    if act[-1] in ('Axis','Sparse','Pivot4','Axis4'):return ex.action(x,act,H)
    return A.top(x,act,H)
def study(tag,path,kind):
    if kind in ['exam','math']:
        pilot38.action=dispatch
        run38(tag,path,held if kind=='exam' else math32.mathdata,['ref','Axis','Sparse','Pivot4'],kind+'39')
        shutil.copy2(g.D/'measure38'/(tag+'_'+kind+'39.csv'),g.D/'measure39'/(tag+'_'+kind+'39.csv'))
    elif kind=='choice':
        A.prepare(tag)
        methods=['ref','Axis','Pivot4','Sparse','sinkK','MSE','Odds','Joint','D64','Mass','Raw','Energy','Weighted']
        origex=e.examples
        ex.original=(lambda m,tag,ds:origex(m,'q25' if tag=='mini' else tag,ds))
        W.rec32base=basewrite
        W.tag0=tag;ex.long29.setup(tag);W.defect=ex.long29.d
        e.Standard=Checkpoint;e.compile_map=configure;e.rec=dispatch;e.components=capture32
        e.getplans=lambda r:{x:x for x in methods}
        e.read=lambda f:read(f) if f.exists() else []
        e.examples=ex.subset;pro10.score=ex.score
        e.run(tag,path,'pro10','letter39',methods)
        shutil.copy2(g.D/(tag+'_letter3921_pro10.csv'),g.D/'measure39'/(tag+'_letter39.csv'))
if __name__=='__main__':study(*sys.argv[1].split('=',1),sys.argv[2])