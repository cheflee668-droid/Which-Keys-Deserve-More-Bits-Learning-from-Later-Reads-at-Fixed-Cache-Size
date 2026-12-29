import os,sys,torch
import center24 as ct
from center24 import e,g
ct.TAG,path=sys.argv[1].split('=',1)
ct.centers=torch.load(g.D/(ct.TAG+'_static24.pt'),map_location='cpu',weights_only=True).cuda().float()
e.compile_map=ct.configure;e.rec=ct.decode;e.getplans=ct.extended
source=e.t.longdata
e.t.longdata=lambda m,ds:source(m,ds)[16:]
os.environ['STREAMS']='48'
e.run(ct.TAG,path,'stream','follow24',['hom','new'])
