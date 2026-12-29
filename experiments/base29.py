"""Fit new baselines with the same published code and data as the 7B controls."""
from origin25 import *
import fit18,eval18 as d
from long29 import setup
def rec(x,a,H):
    d.current,side,_=a
    return d.defect_keys(tag,x.size(2),5.5) if side=='k' else d.defect_values(x,64)
if __name__=='__main__':
    tag,path=sys.argv[1].split('=',1)
    g.settings()
    fit18.Model=Checkpoint
    fit18.fit(tag,path)
    setup(tag)
    d.nativecomp=components
    e.Standard=Checkpoint;e.compile_map=configure;e.rec=rec;e.components=d.comps
    e.getplans=lambda rows:{'def64':'def64'}
    e.read=lambda x:read(x) if x.exists() else []
    e.run(tag,path,'text','base29',['def64'])
