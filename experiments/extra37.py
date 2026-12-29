"Collect Mistral transfers with unchanged earlier rules and splits."
import trade32 as T,guard32 as W, math32
from trade32 import *
import shutil
base=e.examples
def runpanel(tag,path,panel):
    methods=['sinkK','MSE','Odds','Joint','D64']
    e.examples={'Original':base,'Stories':stories,'Math':math32.mathdata,'Exam':T.fresh}[panel]
    W.rec32base=initial
    W.rec32=T.routed
    W.main(tag,path,'trial37'+panel,methods)
    shutil.copy2(tag+'_trial37'+panel+'3221_text.csv','measure37/'+tag+'_'+panel+'_loss.csv')
if __name__=='__main__':
    initial=W.rec32
    tag,path=sys.argv[1].split('=',1)
    for panel in sys.argv[2:] or ['Exam','Math','Original','Stories']:runpanel(tag,path,panel)
