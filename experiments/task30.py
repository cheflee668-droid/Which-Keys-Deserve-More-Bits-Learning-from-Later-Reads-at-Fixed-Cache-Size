from levels30 import *
def matched(x,a,H):
    if a and a[2]=='post64':return play(x,a,H)
    return applygrid(x,a,H)
if __name__=='__main__':
    tag,path=sys.argv[1].split('=',1)
    ds=sys.argv[2]
    methods=['post64','uniform','inside','contract']
    e.Standard=Checkpoint;e.compile_map=configure;e.rec=matched;e.components=capture
    e.getplans=lambda r:{k:k for k in methods}
    e.read=lambda x:read(x) if x.exists() else []
    e.run(tag,path,ds,'task30',methods)
