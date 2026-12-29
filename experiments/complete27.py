"""Build the complete tables using the independent zero-vector and 14B replays."""
from pathlib import Path
import csv,sys,math,numpy as np
root=Path(__file__).resolve().parent
old,joined,obs,out=[root/k for k in ('generated25','generated26','followup','generated27')] if len(sys.argv)==1 else map(Path,sys.argv[1:])
out.mkdir(exist_ok=True)
def read(f):return list(csv.DictReader(f.open(encoding='utf-8-sig',newline='')))
def save(f,x):
    with (out/(f+'.csv')).open('w',encoding='utf8',newline='') as o:
        g=csv.DictWriter(o,fieldnames=list(x[0]));g.writeheader();g.writerows(x)
def load(folder,name):
    return [s.split(' & ') for s in (folder/(name+'.tex')).read_text().splitlines()]
def tex(name,rows):
    for row in rows:
        if row==[r'\midrule']:continue
        assert all(cell.strip(' $\\') not in ['','--','NA','n/a'] for cell in row),row
    (out/(name+'.tex')).write_text('\n'.join(' & '.join(row) for row in rows)+'\n',encoding='utf8')
def patch(row,i,s):
    assert row[i].startswith('--'),row
    row[i]=row[i].replace('--',s)
tables=[load(joined,k+'26') for k in ['models','bench','tasks']]+[load(old,k+'25') for k in ('layout','local')]
models,bench,tasks,layout,local=tables
def find(T,k):return next(row for row in T if row[0]==k)
prior=read(old/'loss25.csv')
allnew=[];check=[]
for tag,name in [('mis','Mistral-7B'),('ll','Llama 3-8B'),('q38','Qwen3-8B'),('q14','Qwen3-14B')]:
    fn='compare25' if tag=='q14' else 'zero27'
    rows=read(obs/(tag+'_'+fn+'21_text.csv'))
    methods={v['method'] for v in rows}
    assert methods==({'preC','bias','preB','step','cstep','int','mx'} if tag=='q14' else {'bias','preB'})
    V={k:np.array([float(t['nll']) for t in sorted([x for x in prior if x['model']==name and x['write']==k],key=lambda z:int(z['window']))]) for k in ('raw','mu','pre')}
    for k in sorted(methods):
        subset=[t for t in rows if t['method']==k]
        assert len(subset)==24 and all(int(t['labels'])==1983 and t['source']==('test' if int(t['item'])<6 else 'worked') for t in subset)
        y={(int(t['item']),int(t['seg'])):float(t['loss']) for t in subset}
        V[k]=np.array([.5*(y[i,0]+y[i,1]) for i in range(12)])
        for i,nll in enumerate(V[k]):
            allnew.append(dict(model=name,window=i,source='WikiText' if i<6 else 'GSM8K',write=k,nll=nll))
    def f(k):return f'{V[k].mean():.5f}'
    for k,b in [('bias','raw'),('preB','pre')]:
        err=max(abs(V[k]-V[b]))
        print(name,k,f(k),f(b),err)
        assert f(k)==f(b) and err<1.e-5
        check.append(dict(model=name,correction=k,reference=b,windows=12,corrected_mean=V[k].mean(),reference_mean=V[b].mean(),max_abs=err))
    row=find(models,name)
    patch(row,8,f('bias'));patch(row,11,f('preB'))
    if tag!='q38':
        line=find(bench,name)
        assert f('preB') in line[8]
        patch(line,9,line[8])
    if tag!='q14':
        patch(find(layout,name),8,f('bias'))
    else:
        patch(row,10,f('preC'))
        layout.append([name,*[f(k) for k in ('raw','step','cstep','int','mx','mu','preC')],f('bias')+r'\\'])
        x=read(obs/'q14_mechanism25.csv')
        assert len(x)==28*320==len(set((z['seg'],z['head'],z['layer']) for z in x))
        assert all(int(z['hasbias'])==0 for z in x)
        held=[z for z in x if z['source']!='wiki']
        assert len(held)==12*320
        def total(a,k):return math.fsum(float(z[k]) for z in a)
        def per(a,k):return 1.e3*total(a,'D'+k)/total(a,'rows')
        keys='raw step cstep int mx center pre preC rot'.split()
        cols=[f'{per(held,k):.2f}' for k in keys]
        local.append([name,*cols[:-1],cols[-1]+r'\\'])
        save('layer14_metrics27',[dict(window=i-16,**{k:per([z for z in held if int(z['seg'])==i],k) for k in keys}) for i in range(16,28)])
        print('Pre-M',f('preC'),'local',cols)
save('decoder_updates27',allnew)
save('zero_checks27',check)
line=find(tasks,'MSE')
patch(line,2,r'$0.00\pm0.00$');patch(line,3,'0')
for tab,k in zip(tables,['models','bench','tasks','layout','local']):tex(k+'27',tab)
