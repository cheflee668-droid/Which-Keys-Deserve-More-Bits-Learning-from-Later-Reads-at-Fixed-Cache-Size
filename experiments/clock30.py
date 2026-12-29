"""Timed packed round trip on a common 64-token Qwen2.5-7B input. No attention or model timing."""
from origin25 import *
import random
from levels30 import codegrid
from codec29 import grouped,choose,labels,pack,unpack,cast
@torch.inference_mode()
def run(tag,path):
    g.settings();m=Checkpoint(path)
    ids=m.ids('validation',64,1,12288)
    X=m.param(m.root+'embed_tokens.weight')[ids].bfloat16().cuda()
    pos,cs=m.position(X)
    for i in range(m.cfg.num_hidden_layers):
        layer=m.layer(i)
        if i==27:
            att=layer.self_attn
            y=grouped(prekeys(att,layer.input_layernorm(X))).contiguous()
            b=att.k_proj.bias.float().reshape(1,-1,1,1,128).expand(1,-1,1,2,128).flatten(-2).unsqueeze(-1)
            break
        X=layer(X,position_ids=pos,position_embeddings=cs)
    assert y.shape==(1,4,1,256,32)
    def one(name):
        if name in ('inside','uniform','contract','outside'):return codegrid(y-b,name)+b
        if name=='all':
            z=y-b
            l,h=z.aminmax(dim=-1,keepdim=True)
            l,h=cast(l),cast(h)
            use=torch.ones_like(l,dtype=torch.bool)
            return unpack(pack(labels(z,l,h)[0],l,h,use),b)[0]
        kind,count=name.split('_')
        return choose(y,b,kind,int(count))[0]
    names=['uniform','contract','inside','outside','all','mse_32','jfree_0','best_0','fit_0']
    order=random.Random(29);stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    rows=[]
    with torch.cuda.stream(stream):
        graphs={}
        for nm in names:
            for _ in range(5):ref=one(nm)
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):output=one(nm)
            graph.replay()
            assert torch.equal(ref,output)
            graphs[nm]=(graph,output)
        for rep in range(-1,9):
            order.shuffle(names)
            for nm in names:
                start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                start.record()
                for i in range(100):graphs[nm][0].replay()
                end.record();end.synchronize()
                if rep>=0:rows.append(dict(repetition=rep,method=nm,microseconds=start.elapsed_time(end)*10))
    save(g.D/(tag+'_clock30.csv'),rows)
    for nm in names:print(nm,sum(r['microseconds'] for r in rows if r['method']==nm)/9)
if __name__=='__main__':run(*sys.argv[1].split('=',1))
