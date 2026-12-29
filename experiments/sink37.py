"Causal sink intervention. Preserve all original group fits and restore the same native prefix in K and V on every layer."
import sweep31 as sw,paired30 as pair
from paired30 import *
grid={'Full':'F','Both':'B79','Inner':'I79','Outer':'O79'}
def seal(x,a,H):
    if not a:return x
    i,side,title=a
    prefix,mode=title.split('_')
    n=int(prefix)
    if mode in grid:
        z=sw.apply(x,(i,side,grid[mode]),H)
    else:
        z=pair.play(x,(i,side,{'Gain':'full','Plus':'clip'}[mode]),H)
    if n:
        z[:,:,:n]=x[:,:,:n]
    return z
if __name__=='__main__':
    tag,path=sys.argv[1].split('=',1)
    methods=[str(n)+'_'+m for n in (4,64) for m in ('Gain','Plus',*grid)]
    if len(sys.argv)>2:methods=sys.argv[2:]
    pair.play0=pair.play
    orig.static=torch.load(g.D/f'{tag}_const25.pt',weights_only=True,map_location='cpu').float().cuda()
    e.Standard=Checkpoint;e.compile_map=configure;e.rec=seal;e.components=capture
    e.getplans=lambda r:{k:k for k in methods}
    e.read=lambda x:read(x) if x.exists() else []
    e.run(tag,path,'text','sink37',methods)
    import shutil
    shutil.copy2(g.D/(tag+'_sink3721_text.csv'),Path('measure37')/(tag+'_sink.csv'))
