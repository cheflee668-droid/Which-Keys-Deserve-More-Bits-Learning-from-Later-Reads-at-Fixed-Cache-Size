from score40 import *
import gzip,hashlib,forecast41
def stories41(m,tag,ds):
    src=g.D/'data'/'TinyStories-valid.txt'
    if not src.exists():src=g.D.parent/'data'/'TinyStories-valid.txt'
    if src.exists():
        docs=src.read_text(encoding='utf8').split('<|endoftext|>');start=1100
    else:
        docs=gzip.decompress((g.D/'Tiny1600.txt.gz').read_bytes()).decode().split('<|endoftext|>');start=1100
    seq=[];buf=[];anchor=start
    for j in range(start,len(docs)):
        buf+=m.tok.encode(docs[j].strip()+'\n\n',add_special_tokens=False).ids
        if len(buf)<512:continue
        ids=torch.tensor(buf[:512])
        source='story_'+str(anchor)+'_'+str(j)+'_'+hashlib.sha256(ids.numpy().tobytes()).hexdigest()
        seq.append((ids,(source,len(seq),0)));buf=[];anchor=j+1
        if len(seq)==96:break
    assert len(seq)==96,(start,len(seq))
    return [(torch.stack([t for t,_ in seq[j:j+6]]),[u for _,u in seq[j:j+6]]) for j in range(0,96,6)]
if __name__=='__main__':
    tag,path=sys.argv[1].split('=',1)
    prepare40(tag)
    flag=torch.tensor(forecast41.predict(tag)['selected'],device='cuda')[:,None,None]
    for name,f in [('Top',flag),('Rest',~flag)]:
        A.layouts[name]=torch.where(f,A.layouts['Mass'],A.layouts['Flat'])
        A.schemes[name]=(name,'First')
    run38(tag,path,stories41,['Mass','Flat','Top','Rest'],'focus41')
    fn=tag+'_focus41.csv'
    (g.D/'measure38'/fn).replace(g.D/'measure41'/fn)
