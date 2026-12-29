"""Use questions on the remaining streams with the identical decoder and ordering."""
import replay21 as a
from replay21 import sys
source=a.t.longdata
def last(m,ds):
    return source(m,ds)[16:]
a.t.longdata=last
if __name__=='__main__':a.run(*sys.argv[1].split('=',1),'stream','rest',['fit16','mse16','end16','fitmix16'])
