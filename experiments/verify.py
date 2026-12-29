"""Rebuild the paper tables without GPU, prompts, models or network access."""
from pathlib import Path
import csv, hashlib, sys, subprocess, math
from collections import defaultdict
root=Path(__file__).resolve().parent
def read(x):
    with x.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
manifest=read(root/'manifest.csv')
for row in manifest:
    x=root/row['file']
    assert x.is_file() and hashlib.sha256(x.read_bytes()).hexdigest()==row['sha256'],x.name
print(len(manifest),'archive files matched their fingerprints.')
subprocess.run([sys.executable,'audit21.py'],cwd=root,check=True)
g=root/'generated'
files=sorted((root/'published').glob('*'))
assert {x.name for x in files}=={x.name for x in g.glob('*.csv')}|{x.name for x in g.glob('*.tex')}
def compare(a,b):
    if a==b:return True
    try:return math.isclose(float(a),float(b),rel_tol=5.e-9,abs_tol=5.e-9)
    except ValueError:return False
for p in files:
    target=g/p.name
    if p.suffix=='.tex':
        assert p.read_text(encoding='utf8')==target.read_text(encoding='utf8'),p.name
    else:
        a,b=read(p),read(target)
        assert len(a)==len(b) and all(x.keys()==y.keys() and all(compare(x[k],y[k]) for k in x) for x,y in zip(a,b)),p.name
u=defaultdict(dict)
for r in read(g/'local.csv'):
    if r['method'] in ('fit16','mse16'):
        u[r['model'],r['tensor'],r['window']][r['method']]=(float(r['nmse']),float(r['loss']))
count=sum(z['fit16'][0]>z['mse16'][0] and z['fit16'][1]<z['mse16'][1] for z in u.values())
assert count==len(u)==96
h=read(g/'witness.csv')
cert=[x for x in h if int(x['certified'])]
assert len(h)==944 and len(cert)==136 and all(int(x['beats']) and x['temporal_action']=='9' for x in cert)
assert sum(int(x['beats']) for x in h)==918 and sum(x['chosen']=='t9' for x in cert)==102
m=read(g/'maps.csv')
assert len(m)==1888 and sum(x['fit16']!=x['end16'] for x in m)==34
assert len(read(g/'short.csv'))==4*24*12
assert len(read(g/'stream.csv'))==4*8*16+2*48*4
print('Verified',len(files),'published tables, chart inputs and summary CSVs.')
print('Checked 96 matched local comparisons, 944 key heads, 1888 deployed decisions and all decoder observations.')


subprocess.run([sys.executable,'audit24.py','added','results','generated','generated24'],cwd=root,check=True)
g24=root/'generated24'
more=sorted((root/'published24').glob('*'))
assert {x.name for x in more}=={x.name for x in g24.iterdir()}
for src in more:
    tgt=g24/src.name
    if src.suffix=='.tex':
        assert src.read_text(encoding='utf8')==tgt.read_text(encoding='utf8'),src.name
    else:
        a,b=read(src),read(tgt)
        assert len(a)==len(b) and all(x.keys()==y.keys() and all(compare(x[k],y[k]) for k in x) for x,y in zip(a,b)),src.name
print('Verified',len(more),'additional tables, figure coordinates and result sets.')

subprocess.run([sys.executable,'audit25.py','fresh','generated24','results','added','generated25'],cwd=root,check=True)
g25=root/'generated25'
more=sorted((root/'published25').glob('*'))
assert {x.name for x in more}=={x.name for x in g25.iterdir()}
for src in more:
    tgt=g25/src.name
    if src.suffix=='.tex':
        assert src.read_text(encoding='utf8')==tgt.read_text(encoding='utf8'),src.name
    else:
        a,b=read(src),read(tgt)
        assert len(a)==len(b) and all(x.keys()==y.keys() and all(compare(x[k],y[k]) for k in x) for x,y in zip(a,b)),src.name
print('Verified',len(more),'additional tables, figure coordinates and result sets.')

subprocess.run([sys.executable,'compose26.py'],cwd=root,check=True)
g26=root/'generated26'
more=sorted((root/'published26').glob('*'))
assert {x.name for x in more}=={x.name for x in g26.iterdir()}
for src in more:
    tgt=g26/src.name
    if src.suffix=='.tex':
        assert src.read_text(encoding='utf8')==tgt.read_text(encoding='utf8'),src.name
    else:
        a,b=read(src),read(tgt)
        assert len(a)==len(b) and all(x.keys()==y.keys() and all(compare(x[k],y[k]) for k in x) for x,y in zip(a,b)),src.name
print('Verified',len(more),'additional tables, figure coordinates and result sets.')

subprocess.run([sys.executable,'complete27.py'],cwd=root,check=True)
g27=root/'generated27'
more=sorted((root/'published27').glob('*'))
assert {x.name for x in more}=={x.name for x in g27.iterdir()}
for src in more:
    tgt=g27/src.name
    if src.suffix=='.tex':
        assert src.read_text(encoding='utf8')==tgt.read_text(encoding='utf8'),src.name
    else:
        a,b=read(src),read(tgt)
        assert len(a)==len(b) and all(x.keys()==y.keys() and all(compare(x[k],y[k]) for k in x) for x,y in zip(a,b)),src.name
print('Verified',len(more),'additional tables, figure coordinates and result sets.')

subprocess.run([sys.executable,'audit28.py'],cwd=root,check=True)
g28=root/'generated28'
more=sorted((root/'published28').glob('*'))
assert {x.name for x in more}=={x.name for x in g28.iterdir()}
for src in more:
    tgt=g28/src.name
    if src.suffix=='.tex':
        assert src.read_text(encoding='utf8')==tgt.read_text(encoding='utf8'),src.name
    else:
        a,b=read(src),read(tgt)
        assert len(a)==len(b) and all(x.keys()==y.keys() and all(compare(x[k],y[k]) for k in x) for x,y in zip(a,b)),src.name
print('Verified',len(more),'additional tables, figure coordinates and result sets.')

subprocess.run([sys.executable,'audit29.py'],cwd=root,check=True)
g29=root/'generated29'
more=sorted((root/'published29').glob('*'))
assert {x.name for x in more}=={x.name for x in g29.iterdir()}
for src in more:
    tgt=g29/src.name
    if src.suffix=='.tex':
        assert src.read_text(encoding='utf8')==tgt.read_text(encoding='utf8'),src.name
    else:
        a,b=read(src),read(tgt)
        assert len(a)==len(b) and all(x.keys()==y.keys() and all(compare(x[k],y[k]) for k in x) for x,y in zip(a,b)),src.name
print('Verified',len(more),'additional tables, figure coordinates and result sets.')

subprocess.run([sys.executable,'audit30.py'],cwd=root,check=True)
g30=root/'generated30'
more=sorted((root/'published30').glob('*'))
assert {x.name for x in more}=={x.name for x in g30.iterdir()}
for src in more:
    tgt=g30/src.name
    if src.suffix=='.tex':
        assert src.read_text(encoding='utf8')==tgt.read_text(encoding='utf8'),src.name
    else:
        a,b=read(src),read(tgt)
        assert len(a)==len(b) and all(x.keys()==y.keys() and all(compare(x[k],y[k]) for k in x) for x,y in zip(a,b)),src.name
print('Verified',len(more),'additional tables, figure coordinates and result sets.')

subprocess.run([sys.executable,'audit31.py'],cwd=root,check=True)
g31=root/'generated31'
more=sorted((root/'published31').glob('*'))
assert {x.name for x in more}=={x.name for x in g31.iterdir()}
for src in more:
    tgt=g31/src.name
    if src.suffix=='.tex':
        assert src.read_text(encoding='utf8')==tgt.read_text(encoding='utf8'),src.name
    else:
        a,b=read(src),read(tgt)
        assert len(a)==len(b) and all(x.keys()==y.keys() and all(compare(x[k],y[k]) for k in x) for x,y in zip(a,b)),src.name
print('Verified',len(more),'additional tables, figure coordinates and result sets.')

subprocess.run([sys.executable,'audit32.py'],cwd=root,check=True)
g32=root/'generated32'
more=sorted((root/'published32').glob('*'))
assert {x.name for x in more}=={x.name for x in g32.iterdir()}
for src in more:
    tgt=g32/src.name
    if src.suffix=='.tex':
        assert src.read_text(encoding='utf8')==tgt.read_text(encoding='utf8'),src.name
    else:
        a,b=read(src),read(tgt)
        assert len(a)==len(b) and all(x.keys()==y.keys() and all(compare(x[k],y[k]) for k in x) for x,y in zip(a,b)),src.name
print('Verified',len(more),'additional tables, figure coordinates and result sets.')

subprocess.run([sys.executable,'audit36.py'],cwd=root,check=True)
newfiles=sorted((root/'published36').iterdir())
assert len(list((root/'measure36').glob('*.csv')))==50
assert {x.name for x in newfiles}=={x.name for x in (root/'generated36').iterdir()}
for src in newfiles:
    tgt=root/'generated36'/src.name
    if src.suffix=='.tex':
        assert src.read_text(encoding='utf8')==tgt.read_text(encoding='utf8'),src.name
    else:
        a,b=read(src),read(tgt)
        assert len(a)==len(b) and all(x.keys()==y.keys() and all(compare(x[k],y[k]) for k in x) for x,y in zip(a,b)),src.name
print('Verified the 50 new raw files and',len(newfiles),'new outputs.')

subprocess.run([sys.executable,'audit37.py'],cwd=root,check=True)
newfiles=sorted((root/'published37').iterdir())
assert len(list((root/'measure37').glob('*.csv')))==48
assert {x.name for x in newfiles}=={x.name for x in (root/'generated37').iterdir()}
for src in newfiles:
    tgt=root/'generated37'/src.name
    if src.suffix=='.tex':
        assert src.read_text(encoding='utf8')==tgt.read_text(encoding='utf8'),src.name
    else:
        a,b=read(src),read(tgt)
        assert len(a)==len(b) and all(x.keys()==y.keys() and all(compare(x[k],y[k]) for k in x) for x,y in zip(a,b)),src.name
print('Verified the 48 new raw files and',len(newfiles),'new outputs.')

subprocess.run([sys.executable,'audit38.py'],cwd=root,check=True)
newfiles=sorted((root/'published38').iterdir())
assert len(list((root/'measure38').glob('*.csv')))==62
assert {x.name for x in newfiles}=={x.name for x in (root/'generated38').iterdir()}
for src in newfiles:
    tgt=root/'generated38'/src.name
    if src.suffix=='.tex':
        assert src.read_text(encoding='utf8')==tgt.read_text(encoding='utf8'),src.name
    else:
        a,b=read(src),read(tgt)
        assert len(a)==len(b) and all(x.keys()==y.keys() and all(compare(x[k],y[k]) for k in x) for x,y in zip(a,b)),src.name
print('Verified the 62 new raw files and',len(newfiles),'new outputs.')

subprocess.run([sys.executable,'audit39.py'],cwd=root,check=True)
newfiles=sorted((root/'published39').iterdir())
assert len(list((root/'measure39').glob('*.csv')))==94
assert {x.name for x in newfiles}=={x.name for x in (root/'generated39').iterdir()}
for src in newfiles:
    tgt=root/'generated39'/src.name
    if src.suffix=='.tex':
        assert src.read_text(encoding='utf8')==tgt.read_text(encoding='utf8'),src.name
    else:
        a,b=read(src),read(tgt)
        assert len(a)==len(b) and all(x.keys()==y.keys() and all(compare(x[k],y[k]) for k in x) for x,y in zip(a,b)),src.name
print('Verified the 94 new raw files and',len(newfiles),'new outputs.')

subprocess.run([sys.executable,'identities40.py'],cwd=root,check=True)
subprocess.run([sys.executable,'audit40.py'],cwd=root,check=True)
newfiles=sorted((root/'published40').iterdir())
assert len(list((root/'measure40').glob('*.csv')))==25
assert {x.name for x in newfiles}=={x.name for x in (root/'generated40').iterdir()}
for src in newfiles:
    tgt=root/'generated40'/src.name
    if src.suffix=='.tex':
        assert src.read_text(encoding='utf8')==tgt.read_text(encoding='utf8'),src.name
    else:
        a,b=read(src),read(tgt)
        assert len(a)==len(b) and all(x.keys()==y.keys() and all(compare(x[k],y[k]) for k in x) for x,y in zip(a,b)),src.name
print('Verified the 25 new raw files and',len(newfiles),'new outputs.')

subprocess.run([sys.executable,'audit41.py'],cwd=root,check=True)
newfiles=sorted((root/'published41').iterdir())
assert len(list((root/'measure41').glob('*.csv')))==35
assert {x.name for x in newfiles}=={x.name for x in (root/'generated41').iterdir()}
for src in newfiles:
    tgt=root/'generated41'/src.name
    if src.suffix=='.tex':
        assert src.read_text(encoding='utf8')==tgt.read_text(encoding='utf8'),src.name
    else:
        a,b=read(src),read(tgt)
        assert len(a)==len(b) and all(x.keys()==y.keys() and all(compare(x[k],y[k]) for k in x) for x,y in zip(a,b)),src.name
print('Verified the 35 new raw files and',len(newfiles),'new outputs.')

subprocess.run([sys.executable,'audit42.py'],cwd=root,check=True)
newfiles=sorted((root/'published42').iterdir())
assert len(list((root/'measure42').glob('*.csv')))==30
assert {x.name for x in newfiles}=={x.name for x in (root/'generated42').iterdir()}
for src in newfiles:
    tgt=root/'generated42'/src.name
    if src.suffix=='.tex':
        assert src.read_text(encoding='utf8')==tgt.read_text(encoding='utf8'),src.name
    else:
        a,b=read(src),read(tgt)
        assert len(a)==len(b) and all(x.keys()==y.keys() and all(compare(x[k],y[k]) for k in x) for x,y in zip(a,b)),src.name
print('Verified the 30 new raw files and',len(newfiles),'new outputs.')

subprocess.run([sys.executable,'audit43.py'],cwd=root,check=True)
newfiles=sorted((root/'published43').iterdir())
assert len(list((root/'measure43').glob('*')))==26
assert {x.name for x in newfiles}=={x.name for x in (root/'generated43').iterdir()}
for src in newfiles:
    tgt=root/'generated43'/src.name
    if src.suffix=='.tex':
        assert src.read_text(encoding='utf8')==tgt.read_text(encoding='utf8'),src.name
    else:
        a,b=read(src),read(tgt)
        assert len(a)==len(b) and all(x.keys()==y.keys() and all(compare(x[k],y[k]) for k in x) for x,y in zip(a,b)),src.name
print('Verified the 26 new raw files and',len(newfiles),'new outputs.')
