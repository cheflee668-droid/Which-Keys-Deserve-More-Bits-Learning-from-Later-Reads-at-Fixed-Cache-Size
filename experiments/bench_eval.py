"""Out-of-sample evaluation with a frozen scale policy. No test-time fitting."""
from scale_study import *
import string,re
def chat(q):
    return '<|im_start|>user\n'+q+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
def problem_sets():
    allq=[]
    for ds,f in [('aime24','aime24.parquet'),('aime25','aime25.jsonl'),('aime26','aime26.jsonl')]:
        for j,x in enumerate(corpus(f)):
            allq.append((ds,j,x['problem'].strip(),str(int(x['answer']))))
    assert len(allq)==len(set(x[2] for x in allq))==90
    for j,x in enumerate(corpus('gsm.parquet')):
        a=x['answer'].rsplit('####',1)[1].strip().replace(',','')
        assert re.fullmatch('-?[0-9]+',a),(j,a[:16])
        allq.append(('gsm',j,x['question'].strip(),a))
    for j,x in enumerate(corpus('math500.jsonl')):
        allq.append(('math500',j,x['problem'].strip(),x['answer'].strip()))
    return allq
def enc(tok,q):return tok.encode(q,add_special_tokens=False).ids
def task(tok,ds):
    # No answer input for ARC. Math is independently teacher-forced on the reference answer.
    jobs=[]
    if ds=='arc':
        for j,x in enumerate(corpus('arc.parquet')):
            opts=x['choices']['text']
            letters=string.ascii_uppercase[:len(opts)]
            target=x['choices']['label'].index(x['answerKey'])
            ids=enc(tok,chat('Choose the correct option. Output only its letter.\n'+x['question'].strip()+'\n'+'\n'.join(f'{c}. {o}' for c,o in zip(letters,opts))))
            info=dict(dataset='arc',index=j,at=[len(ids)-1],targets=[target],choices=[enc(tok,c)[0] for c in letters])
            assert all(len(enc(tok,c))==1 for c in letters)
            jobs.append((ids,info))
        assert len(jobs)==1172
    else:
        for d,j,q,a in problem_sets():
            ids=enc(tok,chat('Give only the final answer. Do not include reasoning or units.\n'+q))
            ans=enc(tok,a)
            assert ans and len(ids)>1
            info=dict(dataset=d,index=j,at=list(range(len(ids)-1,len(ids)+len(ans)-1)),targets=ans)
            jobs.append((ids+ans[:-1],info))
        assert len(jobs)==1909
    groups={}
    for ids,info in jobs:
        t=64*math.ceil(len(ids)/64)
        groups.setdefault(t,[]).append((ids,info))
    for t in sorted(groups):
        group=groups[t]
        log(ds,'bucket',t,len(group))
        for j in range(0,len(group),max(8,131072//t)):
            batch=group[j:j+max(8,131072//t)]
            yield torch.tensor([ids+[248044]*(t-len(ids)) for ids,_ in batch]),[o for _,o in batch]
def stream(tok,ds):
    if ds=='wiki':
        x=wiki(tok,'test')
        assert x.shape==(580,512)
    elif ds=='story':
        # Exclude calibration and evaluation prefixes by skipping the first 800 raw stories.
        if not (D/'Tiny1600.txt.gz').exists():
            sep='<|endoftext|>'
            source=(D/'data/TinyStories-valid.txt').read_text(encoding='utf8')
            (D/'Tiny1600.txt.gz').write_bytes(gzip.compress(sep.join(source.split(sep)[:1600]).encode()))
        stories=gzip.decompress((D/'Tiny1600.txt.gz').read_bytes()).decode().split('<|endoftext|>')
        text='\n\n'.join(s.strip() for s in stories[800:1600])
        ids=torch.tensor(enc(tok,text))
        x=ids[:len(ids)//512*512].view(-1,512)
    elif ds=='worked':
        docs=[x['problem']+'\n'+x['solution'] for x in corpus('math500.jsonl')]
        docs.extend(x['question']+'\n'+x['answer'] for x in corpus('gsm.parquet'))
        ids=torch.tensor(enc(tok,'\n\n'.join(docs)))
        x=ids[:len(ids)//512*512].view(-1,512)
    else:raise ValueError(ds)
    log(ds,len(x),hashlib.sha256(x.numpy().tobytes()).hexdigest())
    return x
def modes(policy,ds):
    target=policy['chosen']
    grid=['full','only3','only19','log4']
    if target is not None:
        if target not in [3,19]:grid.append('only'+str(target))
        grid.append('select4')
    if ds in ['arc','answers']:grid.append('reference')
    return grid
@torch.inference_mode()
def bench(name,w,tok,ds,pol,part=0,parts=1):
    methods=modes(pol,ds)
    log(name,ds,methods,'policy',pol['chosen'])
    result=[]
    label=f'{name}_new_{ds}'+(f'_{part}of{parts}' if parts>1 else '')
    if ds in ['arc','answers']:
        for ids,items in task(tok,ds):
            rows=measure(w,ids,methods,pol,items=items)
            result.extend(rows)
            save(label,result)
    else:
        x=stream(tok,ds)
        for j in range(128*part,len(x),128*parts):
            rows=measure(w,x[j:j+128],methods,pol)
            for r in rows:r.update(dataset=ds,index=j+r['idx'])
            result.extend(rows)
            save(label,result)
            log(name,ds,'complete through',min(len(x),j+128))
    log('DONE',name,ds,len(result))
if __name__=='__main__':
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get('CAP','.265')))
    name,path=sys.argv[1].split('=',1)
    model=Path(path)
    pol=json.loads((D/(name+'_policy.json')).read_text())
    tok=Tokenizer.from_file(str(model/'tokenizer.json'))
    w=Weight(model)
    for x in sys.argv[2:]:
        ds,*part=x.split(':')
        bench(name,w,tok,ds,pol,*map(int,part))
