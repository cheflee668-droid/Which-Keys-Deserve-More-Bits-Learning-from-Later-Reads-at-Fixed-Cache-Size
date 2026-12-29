"""Run the same frozen DEFECT D64 encoders on long streams and isolated questions."""
import sys,os,importlib.util
import numpy as np
import eval18 as d
import fit18
import replay21 as e
from model21 import components
def config(plan,i,side,h):return i,side
def restore(x,idx,H):
    d.current,side=idx
    if side=='k':return d.defect_keys('q25',x.size(2),5.5)
    return d.defect_values(x,64)
if __name__=='__main__':
    tag,path=sys.argv[1].split('=',1)
    assert tag=='q25'
    spec=importlib.util.spec_from_file_location("defect_kernels_local",fit18.ROOT/"attention"/"kernels.py")
    d.Kern=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=d.Kern
    spec.loader.exec_module(d.Kern)
    d.assign={};d.verified=set();d.name=tag;d.using_def=True
    for row in e.read(d.D/(tag+'_def18.csv')):
        key=float(row['target']),int(row['layer'])
        a=d.assign.setdefault(key,[])
        assert len(a)==int(row['pair'])
        a.append(int(row['bit']))
    assert np.mean([b for (u,i),arr in d.assign.items() if u==5.5 for b in arr])==5.5
    d.nativecomp=components
    e.components=d.comps;e.compile_map=config;e.rec=restore
    e.getplans=lambda unused:{'def64':1}
    import babi28 as t
    t.ct.configure=config
    t.ct.decode=restore
    t.components=d.comps
    n=int(sys.argv[2])
    t.run(tag,path,n,int(sys.argv[3]),['def64'])
