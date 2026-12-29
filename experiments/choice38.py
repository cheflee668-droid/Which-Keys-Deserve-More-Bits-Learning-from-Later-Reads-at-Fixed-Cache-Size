import plan38 as A
from plan38 import *
import exam37 as test,pro10
if __name__=='__main__':
    tag,path=sys.argv[1].split('=',1)
    A.prepare(tag)
    methods=['Mass','Raw','Energy','Weighted']
    test.original=e.examples
    W.rec32base=basewrite
    e.Standard=Checkpoint;e.compile_map=configure;e.rec=top;e.components=capture32
    e.getplans=lambda r:{x:x for x in methods}
    e.read=lambda x:read(x) if x.exists() else []
    e.examples=test.subset;pro10.score=test.score
    e.run(tag,path,'pro10','choice38',methods)
    shutil.copy2(tag+'_choice3821_pro10.csv','measure38/'+tag+'_choice38.csv')
