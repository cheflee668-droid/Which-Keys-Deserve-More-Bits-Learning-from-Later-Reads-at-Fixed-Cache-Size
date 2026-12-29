import sys
from origin25 import downstream,e
original=e.run
def run(tag,path,ds,name,methods):
    return original(tag,path,ds,'zero27',methods)
e.run=run
if __name__=='__main__':
    tag,path=sys.argv[1].split('=',1)
    downstream(tag,path,'text',['bias','preB'])
