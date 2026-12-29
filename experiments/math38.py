from plan38 import *
if __name__=='__main__':
    tag,path=sys.argv[1].split('=',1)
    prepare(tag)
    run38(tag,path,math32.mathdata,names,'math38')
