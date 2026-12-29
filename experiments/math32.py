"""Independent packs of MATH-500 training-free teacher-forced problem and solution text."""
import guard32 as a
from guard32 import *
import json,hashlib
def mathdata(m,tag,ds):
    path=Path(os.getenv('MATH32',str(g.D.parent/'bench'/'math500.jsonl')))
    lines=path.read_bytes()
    g.log('math',hashlib.sha256(lines).hexdigest())
    buf=[];seq=[];first=0
    for j,line in enumerate(lines.decode().splitlines()):
        row=json.loads(line)
        buf+=m.tok.encode(row['problem']+'\n'+row['solution']+'\n\n',add_special_tokens=False).ids
        if len(buf)<512:continue
        seq.append((torch.tensor(buf[:512]),('math'+str(first)+'_'+str(j),len(seq),0)))
        first=j+1
        buf=[]
        if len(seq)==96:break
    assert len(seq)==96,len(seq)
    return [(torch.stack([t for t,_ in seq[j:j+8]]),[u for _,u in seq[j:j+8]]) for j in range(0,96,8)]
if __name__=='__main__':
    e.examples=mathdata
    a.main(*sys.argv[1].split('=',1),'math',sys.argv[2:])
