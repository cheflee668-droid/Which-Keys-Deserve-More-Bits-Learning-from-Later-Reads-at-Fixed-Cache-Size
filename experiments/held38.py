from plan38 import *
def held(m,tag,ds):
    import pro10,string,random
    used={int(row['row']) for row in read(g.D/'pro10_sample.csv')}
    pool=[(i,r) for i,r in enumerate(pro10.rows()) if i not in used and len(r['options'])==10]
    random.Random(32091).shuffle(pool)
    seq=[];buf=[];items=[]
    for i,r in pool:
        s=r['question'].strip()+'\n'+'\n'.join(f'{c}. {o}' for c,o in zip(string.ascii_uppercase,r['options']))+'\nAnswer: '+r['answer']+'\n\n'
        buf+=m.tok.encode(s,add_special_tokens=False).ids
        items.append(str(i))
        if len(buf)<512:continue
        seq.append((torch.tensor(buf[:512]),('exam'+'_'.join(items),len(seq),0)))
        buf=[];items=[]
        if len(seq)==224:break
    assert len(seq)==224
    return [(torch.stack([t for t,_ in seq[j:j+8]]),[u for _,u in seq[j:j+8]]) for j in range(96,224,8)]

if __name__=='__main__':
    tag,path=sys.argv[1].split('=',1)
    prepare(tag)
    run38(tag,path,held,['Mass','sinkK','MSE','Raw','Energy','Weighted','D64'],'held38')
