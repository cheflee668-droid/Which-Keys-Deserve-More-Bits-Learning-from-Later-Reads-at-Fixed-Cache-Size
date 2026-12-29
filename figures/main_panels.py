"""Regenerate the three vector figures at publication size. Python 3, standard library only.
Run: python main_panels.py /path/to/verified/Experiments [output_directory]"""
import csv, sys, math, statistics as stats, re
from pathlib import Path
root=Path(sys.argv[1])
out=Path(sys.argv[2]) if len(sys.argv)>2 else Path(__file__).resolve().parent
out.mkdir(parents=True,exist_ok=True)
def rows(stem):
    with (root/(stem+'.csv')).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def only(items,**keys):
    found=[q for q in items if all(q[k]==v for k,v in keys.items())]
    assert len(found)==1,keys
    return found[0]
def emit(name):
    (out/(name+'.tex')).write_bytes(('\n'.join(s+[r'\end{tikzpicture}'])+'\n').encode())
def start(h):
    return [r'\begin{tikzpicture}[plate,x=1pt,y=1pt,inner sep=0pt,outer sep=0pt,font=\pbody]',
            fr'\path[use as bounding box] (0,0) rectangle (474,{h});']
def label(x,y,t,style=''):s.append(r'\node[%s] at (%.3f,%.3f){%s};'%(style,x,y,t))
def line(x,y,x2,y2,style='rule45'):s.append(r'\draw[%s] (%.3f,%.3f)--(%.3f,%.3f);'%(style,x,y,x2,y2))
def box(x,y,x2,y2,style):s.append(r'\path[%s] (%.3f,%.3f) rectangle (%.3f,%.3f);'%(style,x,y,x2,y2))
def dot(x,y,r,style):s.append(r'\path[%s] (%.3f,%.3f) circle (%.3fpt);'%(style,x,y,r))
def header(x,y,i,title):label(x,y,r'\textbf{('+i+r')\enspace '+title+'}',"anchor=west,font=\\phead")
def fm(x,d=2):
    return ("$-$" if x<0 else "")+f"{abs(x):.{d}f}"
def square(x,y,r,style):box(x-r,y-r,x+r,y+r,style)
def title(x,y,t):label(x,y,t,'anchor=west,font=\\pbody,text=slate45')
sl='font=\\ptick,text=slate45'
left=sl+',anchor=west'
right=sl+',anchor=east'
bf='font=\\pbody\\bfseries'
nav='fill=blue45,draw=white,line width=.55pt'
red='fill=clay45,draw=white,line width=.55pt'
ring='draw=slate45,fill=white,line width=.95pt'
prefix=rows('generated37/prefix37')
names=list(dict.fromkeys(q['model'] for q in prefix))
short=['Qwen2.5-1.5B','Qwen2-7B','Qwen2.5-7B','Mistral-7B','Llama 3-8B','Qwen3-8B','Qwen3-14B']
assert names==short
exam=rows('generated39/recovery39')
lookup=rows('measure38/ll_layout')
# Use the very first channel pair at the first KV head of Llama's second layer.
head=[x for x in lookup if x['layer']=='1' and x['head']=='0']
def pair(role):
    return sorted(int(x['channel']) for x in head if x['rule']=='Mass' and int(x['bits'])==role)
give,take=pair(1)[0],pair(3)[0]
assert (give,take)==(3,1)
def cost_change(rule):
    a,b=[only(head,rule=rule,channel=str(i)) for i in [give,take]]
    return 100*((float(a['one'])+float(b['three']))/(float(a['two'])+float(b['two']))-1)
mse,cost=cost_change('Raw'),cost_change('Mass')
assert (round(mse,1),round(cost,1))==(79.8,-86.4)
s=start(115)
header(0,109,'a','Clipping can hurt prediction')
title(0,94,'NLL increase (mnat/token)')
xs=lambda x:18+123*(x-31.12)/.44
ys=lambda y:24+y*1.84
for val in [0,10,20,30]:
    line(18,ys(val),141,ys(val),'axis45' if val==0 else 'rule45')
    label(13.8,ys(val),val,right)
for val in [31.2,31.3,31.4,31.5]:
    x=xs(val)
    line(x,24,x,21.5,'axis45')
    label(x,16,val,sl)
label(79.5,4.75,r'Key MSE reduction (\%)')
coords=[]
for m in names:
    rr=[q for q in prefix if q['model']==m and q['preserved']=='4']
    assert len(rr)==12
    mean=lambda k:stats.mean(float(x[k]) for x in rr)
    x=100*(1-mean('Plus_mse')/mean('Gain_mse'))
    y=1000*(mean('Plus')-mean('Gain'))
    assert y>0 and 31.17<x<31.52
    coords.append((xs(x),ys(y)))
for k,(x,y) in enumerate(coords):
    dot(x,y,2.85 if k in [0,2] else 2.35,red if k in [0,2] else 'fill=slate45,draw=white,line width=.6pt')
for k in [0,2]:
    x,y=coords[k]
    label(x+5,y+.25,names[k],r'anchor=west,font=\ptick\bfseries,text=clay45')
label(coords[6][0]+4,coords[6][1]+3.5,names[6],left)
label(coords[5][0]-5,coords[5][1]+.2,names[5],right)
# The ribbon covers four equal slots. Only the assignment of slot two changes.
header(158,109,'b','One bit changes hands')
title(158,94,'Llama 3, layer 2, first KV head')
x0=198;w=23
for yy,cut,txt in [(72,2,'Uniform'),(41,1,'Paired')]:
    label(x0-6,yy,txt,'anchor=east')
    box(x0,yy-7,x0+cut*w,yy+7,'fill=steel45')
    box(x0+cut*w,yy-7,x0+4*w,yy+7,'fill=blue45')
    for i in range(1,4):
        if i==cut:line(x0+i*w,yy-7,x0+i*w,yy+7,'white,line width=1.25pt')
        else:
            for j in [-1,1]:line(x0+i*w,yy+7*j,x0+i*w,yy+5.3*j,'white,line width=.62pt')
    label(x0+w*cut/2,yy,str(cut)+' bit'+('s' if cut>1 else ''),r'font=\ptick\bfseries,text=white')
    label(x0+w*(2+cut/2),yy,str(4-cut)+' bits',r'font=\ptick\bfseries,text=white')
label(x0+w,85,'Ch. '+str(give),sl)
label(x0+3*w,85,'Ch. '+str(take),sl)
box(x0+w+.3,48,x0+2*w-.3,65,'fill=blue45!14')
line(x0+1.5*w,63,x0+1.5*w,50,'-stealth,blue45,line width=1.1pt')
label(x0+2*w+3,56.55,'+1 bit',r'anchor=west,font=\ptick,text=blue45')
for x,txt,n,col in [(189,'Key MSE',mse,'clay45'),(260,'Read cost',cost,'blue45')]:
    label(x,21,txt,sl)
    label(x,7,('+' if n>0 else '--')+f'{abs(n):.1f}'+r'\%',r'font=\pvalue\bfseries,text='+col)
header(309,109,'c','Exam NLL above BF16')
title(309,94,'mnat/token')
def key(x,y,colour,t):
    box(x,y-2.7,x+8,y+2.7,'fill='+colour)
    label(x+11,y,t,'anchor=west,font=\\pbody')
key(376,94,'base46','First K')
key(429,94,'blue45','Paired')
# Excess NLL measures the distance to the full-precision model, so both bars start at zero.
for val in [0,10,20,30]:
    line(323,ys(val),472,ys(val),'axis45' if val==0 else 'rule45')
    label(319,ys(val),val,right)
for i,m in enumerate([names[0],names[2],names[4],names[5],names[3]]):
    rec=only(exam,panel='Exam',model=m)
    a,b=[float(rec[t]) for t in ['residual_mnat','baseline_gap_mnat']]
    assert 0<a<b<30 and abs(100*(b-a)/b-float(rec['fraction_pc']))<1.e-5
    x=338+29.75*i
    box(x-10.8,24,x-.55,ys(b),'fill=base46')
    box(x+.55,24,x+10.8,ys(a),'fill=blue45')
    family,size=m.rsplit('-',1)
    label(x,16,size,sl)
    if i>=2:label(x,4.75,family,'font=\\ptick')
    if i==0:
        label(x+14.875,4.75,family,'font=\\ptick')
        line(x-10.5,10.6,x+40.25,10.6,'axis45')
emit('overview_plot')


# Interventions. The paired test for the repair uses the 84 original windows.
s=start(105)
header(0,99,'a','Which levels cause the loss?')
title(0,85,'Key grid')
label(172,85,'NLL cost (mnat/token)','anchor=east,font=\\pbody,text=slate45')
q0=[q for q in prefix if q['preserved']=='0']
assert len(q0)==84
for xx in [39,56.7,74.3,92]:
    line(xx,17,xx,77,'rule45')
for i,(level,ctr) in enumerate([('Full',()),('Inner',(1,2)),('Outer',(0,3)),('Both',(0,1,2,3))]):
    y=70-16.3*i
    label(0,y,level,'anchor=west')
    for j,f in enumerate([-1,-1/3,1/3,1]):
        xx=65.5+26.5*f
        if j in ctr:
            xp=65.5+26.5*f*.794
            box(xp-1.5,y-4.4,xp+1.5,y+4.4,'fill=clay45')
        else:box(xx-1.15,y-4.4,xx+1.15,y+4.4,'fill=steel45')
    d=stats.mean(1000*(float(q[level])-float(q['Full'])) for q in q0)
    assert abs(d-[0,.24,45.43,43.79][i])<.006
    x=108+d*.904
    if d>0:box(108,y-3.1,x,y+3.1,'fill=clay45!84')
    label(172,y,f'{d:.2f}',r'anchor=east,font=\pbody'+(r'\bfseries,text=clay45' if d>1 else ',text=slate45'))
line(108,15,108,76,'axis45')
for x,k in [(39,'-1'),(56.7,'-1/3'),(74.3,'1/3'),(92,'1')]:
    label(x,6,'$'+k+'$',sl)
for k in [0,20,40]:
    x=108+.904*k
    line(x,15,x,12.5,'axis45')
    label(x,6,k,sl)
header(188,99,'b','The leading key')
title(188,85,'Attention KL (mnat/read)')
means=only(rows('generated30/means30'),model='Qwen2.5-7B')
for i,(field,kind) in enumerate([('full','Gain'),('clip','Gain+')]):
    a=float(means['binary_'+field]);b=float(means['kl_'+field])-a
    x=190; y=55-32*i
    label(x,y+12.5,kind,'anchor=west,font=\\pbody\\bfseries')
    label(x+107,y+12.5,f'{a+b:.2f}',r'anchor=east,font=\pbody\bfseries')
    box(x,y-6,x+107,y+6,'fill=pale45')
    box(x,y-6,x+a*.655,y+6,'fill=clay45')
    box(x+a*.655,y-6,x+(a+b)*.655,y+6,'fill=steel45')
    label(x+.655*a/2,y,f'{a:.0f}',r'font=\ptick\bfseries,text=white')
    label(x+.655*(a+b/2),y,f'{b:.0f}',r'font=\ptick\bfseries,text=white')
    
square(192,5,2.84,'fill=clay45')
label(198,5,'Top vs. rest',left)
square(249,5,2.84,'fill=steel45')
label(255,5,'Within rest',left)
header(314,99,'c','Repairing the right positions')
title(314,85,'Saving over shifted repair (mnat/token)')
paired=rows('generated30/paired30')
xx=lambda x:367+105*math.log(x)/math.log(330)
for val in [1,3,10,30,100,300]:
    line(xx(val),14,xx(val),77,'rule45')
    label(xx(val),6,val,sl)
for idx,j in enumerate([0,1,2,4,5,6,3]):
    m=names[j];y=72-9*idx
    label(363,y,m,'anchor=east,font=\\ptick')
    rr=sorted(1000*(float(q['shift'])-float(q['repair'])) for q in paired if q['model']==m)
    assert len(rr)==12 and rr[0]>1 and rr[-1]<330
    # Preserve exact x positions. Resolve coincident dots along y only.
    pts=[]
    def place(t,dist):
        if t==len(rr):return True
        x=xx(rr[t])
        for o in [0.,2.52,-2.52,1.5,-1.5,3.32,-3.32,.86,-.86,2.03,-2.03]:
            if all(math.hypot(x-u,o-d)>dist for u,d in pts):
                pts.append((x,o))
                if place(t+1,dist):return True
                pts.pop()
        return False
    ok=place(0,[2.08,2.25,1.90,2.21,2.30,2.25,2.26][idx])
    assert ok,(m,rr)
    for x,o in pts: dot(x,y+o,1.23,'fill=blue45,draw=white,line width=.25pt')
emit('extremeplot')


# Paired heat strips are normalized per row. Absolute gains stay on the original scales.
layers=rows('generated41/layers41')
interventions=rows('generated41/tests41')
s=start(128)
header(0,122,'a','Can calibration find the most sensitive layer?')
header(275,122,'b','Exam NLL savings over Flat')
title(0,108,'Model')
label(69,108,'Layer',sl)
w=3.97;x0=88
for k in [1,4,8,12,16,20,24,28,32,36]:
    label(x0+w*(k-.5),108,k,sl)
label(254,108,'Peak KL',sl)
title(275,108,'mnat/token')
key(333,108,'blue45','Predicted layer')
key(416,108,'base46','All layers')
X=lambda v:307+v*5.36
for j in [0,5,10,15,20,25]:
    line(X(j),14,X(j),101,'axis45' if j==0 else 'rule45')
    label(X(j),6.5,j,sl)
for i,j in enumerate([4,3,5,2,0]):
    y=93-i*17.6;m=names[j]
    q=[t for t in layers if t['model']==m and t['panel']=='Wiki']
    n=len(q)
    assert [int(t['layer']) for t in q]==list(range(n))
    cal=[float(t['gap']) for t in q]
    obs=[float(t['joint'])/n for t in q]
    k=cal.index(max(cal))
    assert k==obs.index(max(obs)) and k==[1,1,3,2,0][i]
    label(0,y,m,r'anchor=west,font=\pbody')
    label(69,y,str(k+1),bf)
    for sy,data in [(y+3.55,cal),(y-3.55,obs)]:
        for c,val in enumerate(data):
            v=val/max(data)
            rgb='blue45' if val>=0 else 'clay45'
            mix=round(100*abs(v),3)
            assert mix<=100.
            box(x0+w*c,sy-3.25,x0+w*(c+1)-.24,sy+3.25,f'fill={rgb}!{mix}!pale45')
    box(x0+k*w-.33,y-7.05,x0+(k+1)*w+.08,y+7.05,'draw=graphite,line width=.64pt')
    label(268,y,f'{max(obs):.2f}',r'anchor=east,font=\pbody')
    def getgain(family,method):
        return float(only(interventions,model=m,family=family,method=method,baseline='Flat')['saving'])
    one=getgain('Layer swap Exam','One layer')
    all_=getgain('Objective Exam','Paired')
    # Keep the same signed scale. Place the exact score outside each bar, including losses.
    for delta,val,col in [(3.77,one,'blue45'),(-3.77,all_,'base46')]:
        sy=y+delta
        box(X(0),sy-3.23,X(val),sy+3.23,'fill='+col)
        labstyle=r'font=\ptick,text='+('blue45' if delta>0 else 'slate45')
        label(X(val)+(2.6 if val>=0 else -2.6),sy,fm(val),labstyle+(',anchor=west' if val>=0 else ',anchor=east'))
# Two neighbouring strips represent the same layers, independent samples.
label(0,6.5,'Calibration above',left)
label(73,6.5,'Test KL below',left)
label(150,6.5,'$-$',right)
for ix,v in enumerate([-1,-.75,-.5,-.25,0,.25,.5,.75,1]):
    box(154+ix*6.35,4,160+ix*6.35,9,'fill='+('clay45' if v<0 else 'blue45')+f'!{abs(v)*100:.0f}!pale45')
label(215,6.5,'+',left)
emit('profile')

# Add a numerical column to the original unaltered rows. No graphics in tables.
src=(root/'generated43'/'scopeMain43.tex').read_text(encoding='utf8')
curves=rows('generated43/curves43')
buf=[]
for t in src.strip().splitlines():
    name=t.split(' & ')[0]
    a=only(curves,model=name,method='Pool 2')
    net=int(a['net_bits_top'])
    assert abs(net)<=512 and t.endswith(r'\\')
    buf.append(t[:-2]+r' & $%+d$\\'%net)
(out/'net45.tex').write_bytes(('\n'.join(buf)+'\n').encode())

# Match the short throughput rows to the BF16 peak or lower bound from the device table.
src=(root/'generated43'/'speed43.tex').read_text(encoding='utf8').splitlines()
full=(root/'generated43'/'device43.tex').read_text(encoding='utf8').splitlines()
speed=[]
for row in src:
    rt=row.strip().removesuffix(r'\\').split(' & ')
    if not row.strip():continue
    name,batch=rt[:2]
    cols,=[t.strip().removesuffix(r'\\').split(' & ') for t in full
           if t.startswith(name) and t.split(' & ')[1]==batch]
    assert rt[2:]==[cols[4],cols[6],cols[8],cols[9]]
    assert (r'\ge' in cols[3])==(batch=='12')
    if name=='Mistral' and batch=='4':speed.append(r'\addlinespace[3pt]')
    speed.append(' & '.join(rt[:-1]+[cols[3],rt[-1]])+r'\\')
(out/'speed46.tex').write_bytes(('\n'.join(speed)+'\n').encode())
