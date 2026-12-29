from held38 import *
import exam37 as ex,plan38 as A,pilot38,pro10
def score(m,ds,groups,states,label):
    head=m.head();norm=k.weights(m)
    for (_,meta),blk in zip(groups,states):
        batch=torch.stack([z[rec[4]-1] for z,rec in zip(blk,meta)]).cuda()
        logits=k.final_logits(batch,m,norm,head).cpu().double()
        for z,(subject,j,target,opts,n) in zip(logits,meta):
            space=[m.tok.encode(' '+l,add_special_tokens=False).ids for l in 'ABCDEFGHIJ']
            assert all(len(o)==1 for o in space)
            raw=z[opts]
            opts=[o[0] for o in space]
            w=z[opts]; lp=w.log_softmax(0)
            pick=w.argmax().item()
            yield dict(source=subject,item=j,method=label,length=n,answer=target,pick=pick,match=int(pick==target),loss=-lp[target].item(),greedy=int(z.argmax()),exact=int(z.argmax()==opts[target]),bare=int(raw.argmax()),total_bare=float(raw.softmax(0)[target]),logmassdiff=float(w.logsumexp(0)-raw.logsumexp(0)))
def dispatch(x,act,H):
    if not act:return x
    if act[-1]=='KIVI':
        import kivi39
        return kivi39.action(x,act,H)
    if act[-1]=='HQQ':
        import hqq39
        return hqq39.action(x,act,H)
    if act[-1] in ('Axis','Sparse','Pivot4','Axis4'):return ex.action(x,act,H)
    return A.top(x,act,H)
def study(tag,path,kind):
    if kind in ['exam','math']:
        pilot38.action=dispatch
        run38(tag,path,held if kind=='exam' else math32.mathdata,['ref','Axis','Sparse','Pivot4'],kind+'39')
        shutil.copy2(g.D/'measure38'/(tag+'_'+kind+'39.csv'),g.D/'measure39'/(tag+'_'+kind+'39.csv'))
    elif kind=='choice':
        A.prepare(tag)
        methods=['ref','Axis','Pivot4','Sparse','sinkK','MSE','Odds','Joint','D64','Mass','Raw','Energy','Weighted','KIVI','HQQ']
        origex=e.examples
        ex.original=(lambda m,tag,ds:origex(m,'q25' if tag=='mini' else tag,ds))
        W.rec32base=basewrite
        W.tag0=tag;ex.long29.setup(tag);W.defect=ex.long29.d
        e.Standard=Checkpoint;e.compile_map=configure;e.rec=dispatch;e.components=capture32
        e.getplans=lambda r:{x:x for x in methods}
        e.read=lambda f:read(f) if f.exists() else []
        e.examples=ex.subset;pro10.score=score
        e.run(tag,path,'pro10','space39',methods)
        shutil.copy2(g.D/(tag+'_space3921_pro10.csv'),g.D/'measure39'/(tag+'_space39.csv'))
if __name__=='__main__':study(*sys.argv[1].split('=',1),'choice')