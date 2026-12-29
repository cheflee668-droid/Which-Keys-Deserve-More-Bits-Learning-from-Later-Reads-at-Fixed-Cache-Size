"""Rebuild the extra coordinates from the unpacked, verified experiment archive.
Usage: python coordinates.py /path/to/verified/Experiments [destination]
No model weights are required. Output is deterministic, and computed from unrounded inputs.
"""
import csv,sys,re,math,statistics as st
from pathlib import Path
base=Path(sys.argv[1])
out=Path(sys.argv[2]) if len(sys.argv)>2 else Path(__file__).parent
out.mkdir(exist_ok=True,parents=True)
def rows(n,name):
    with (base/('generated'+str(n))/(name+str(n)+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def save(name,data):
    (out/(name+'.tex')).write_bytes(('\n'.join(data)+'\n').encode('utf8'))
names=['Qwen2.5-1.5B','Qwen2-7B','Qwen2.5-7B']
loss=rows(25,'loss')
parts=(base/'generated25'/'decomp25.tex').read_text().splitlines()
outcomes=[]
for i,model in enumerate(names):
    def pair(code):
        a=[s for s in loss if s['model']==model and s['write']==code]
        z={(s['source'],s['window']):float(s['nll']) for s in a}
        assert len(z)==len(a)==12
        return z
    orig,mu=pair('raw'),pair('mu')
    assert orig.keys()==mu.keys()
    v=[1000*(orig[k]-mu[k]) for k in sorted(orig,key=lambda r:(r[0]!='WikiText',int(r[1])))]
    assert sum(k[0]=='WikiText' for k in orig)==6
    assert round(st.mean(v),2)==[78.63,576.18,212.70][i]
    assert round(st.stdev(v),2)==[49.50,184.95,118.66][i]
    s=[e.strip() for e in parts[i].rstrip('\\').split('&')]
    assert s[0]==model
    a,b,c,d,e,h,share=map(float,s[1:])
    # The two contributions have been published to the nearest 0.01 mnat.
    assert abs(100*(a-b)/((a-b)+(d-e))-share)<.12
    outcomes.append(r'\blocksplit{%d}{%.2f}{%.2f}{%.1f}'%(i,a-b,(a-b)+(d-e),share))
    outcomes.append(r'\windowmean{%d}{%.6f}{%s}'%(i,st.mean(v),','.join('%.6f'%x for x in v)))
save('overviewpairs',outcomes)
heads=rows(28,'per_head')
assert len(heads)==len(set((a['model'],a['layer'],a['head']) for a in heads))==1400
assert sum(float(a['fixed'])>float(a['new']) for a in heads)==1135
# Logarithmic positions. Emit explicit coordinates for fast compilation.
cloud=[[],[]]
for a in heads:
    x,y=float(a['fixed']),float(a['new'])
    assert 3<x<4000 and 3<y<4000
    if a['model']=='Qwen2.5-7B' and a['layer']=='28' and a['head']=='2':
        assert round(x,2)==1027.40 and round(y,2)==21.22
        continue
    j=int(a['model'] in names)
    cloud[j].append('(%.5f,%.5f) ellipse (%.2fpt and %.2fpt)'%(1.71*math.log10(x),1.71*math.log10(y),.8+.19*j,1.6+.38*j))
dots=[]
for j,g in enumerate(cloud):
    for k in range(0,len(g),45):
        dots.append('\\fill['+('ash' if j==0 else 'lake')+'] '+' '.join(g[k:k+45])+';')
save('headpoints',dots)
q=[t for t in rows(30,'paired') if t['model']=='Qwen2.5-7B']
assert len(q)==12 and len(set(z['window'] for z in q))==12
delta=[[1000*(float(t[k])-float(t['full'])) for k in ['clip','repair','shift']] for t in q]
assert all(y<z for x,y,z in delta)
assert [round(st.mean(float(t[k]) for t in q),4) for k in ('full','clip','repair','shift')]==[1.5397,1.5820,1.5375,1.5789]
save('repairpairs',[r'\pairpath{%.6f}{%.6f}{%.6f}'%tuple(v) for v in delta]+[r'\grandpath{%.6f}{%.6f}{%.6f}'%tuple(map(st.mean,zip(*delta)))])

g24=base/'generated24'
segments=(g24/'chart24.tex').read_text().splitlines()
means=[s for s in (g24/'repair24.tex').read_text().splitlines() if s.startswith('L28 H2')]
cells=[]
for i,(data,desc) in enumerate(zip(segments,means)):
    v=[float(t) for t in re.findall(r'\(\d+,([\d.]+)\)',data)]
    _,name,between,inside,total=[e.strip() for e in desc.rstrip('\\').split('&')]
    assert len(v)==12 and abs(st.mean(v)-float(total))<.0051
    for j,d in enumerate(v):
        shade=max(0,min(100,round(100*math.log10(d/10)/math.log10(500))))
        cells.append(r'\obs{%d}{%d}{%d}{%d}'%(i,j,d+.5,shade))
    cells.append(r'\component{%d}{%.5f}{%.5f}{%s}{%s}'%(i,math.log10(float(between)),math.log10(float(inside)),between,inside))
assert len(cells)==52
save('segmentcells',cells)

# Figure 8 uses SD across 24 sequences within a model.
lag=(base/'generated37'/'lines37.tex').read_text(encoding='utf8').splitlines()
assert len(lag)==5
save('lines37',lag)

for key in ['scatter38','gains38']:
    save(key,(base/'generated38'/(key+'.tex')).read_text(encoding='utf8').splitlines())
