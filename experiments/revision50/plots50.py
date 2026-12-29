"""Regenerate vector plots from measured prompt-level records."""
import audit50 as a
import numpy as np
from pathlib import Path
out=a.out
def save(k,b):
    (out/(k+'.tex')).write_bytes(('\n'.join([r'\begin{tikzpicture}[x=1cm,y=1cm,inner sep=0pt]',*b,r'\end{tikzpicture}'])+'\n').encode())
def node(x,y,s,f='pbody',col='ink',align='center'):
    return fr'\node[anchor={align},text={col},font=\{f}] at ({x:.4f},{y:.4f}) {{{s}}};'
def line(x,y,u,v,opt='rule45'):
    return fr'\draw[{opt}] ({x:.4f},{y:.4f})--({u:.4f},{v:.4f});'
def rect(x,y,u,v,c):
    return fr'\fill[{c}] ({x:.4f},{y:.4f}) rectangle ({u:.4f},{v:.4f});'
def fig1():
    z=a.scores['ll','Short'];b=[]
    for j,(metric,title,unit,lo,hi,step,gap,factor) in enumerate([
        ('attn','Attention KL','mnat per read',-8,1,.5,2,1000),
        ('both','Attention output','relative squared error '+r'(\(\times 10^{-3}\))',-12,2,1,4,1000),
        ('kl','Vocabulary KL','mnat per token',-10,22,2,10,1000)]):
        y=(z['Clip4',metric]-z['Gain4',metric])*factor
        assert y.min()>=lo and y.max()<hi
        x0=j*5.87
        b.append(node(x0,3.45,r'\textbf{('+chr(j+97)+') '+title+'}',"phead",'black','west'))
        b.append(node(x0,3.00,r'\textbf{'+str((y>0).sum())+' of 128} prompts increase','pbody','clay45' if (y>0).any() else 'blue45','west'))
        counts,edges=np.histogram(y,np.arange(lo,hi+step*.5,step))
        top=40
        assert max(counts)<=top,counts
        X=lambda x:x0+.45+4.70*(x-lo)/(hi-lo)
        Y=lambda s:.1+s*2.37/top
        for t in [0,20,40]:
            b.append(line(X(lo),Y(t),X(hi),Y(t),'rule45' if t else 'axis45'))
            b.append(node(X(lo)-.11,Y(t),str(t),'ptick','slate45','east'))
        for n,left in zip(counts,edges):
            if n:b.append(rect(X(left)+.012,Y(0),X(left+step)-.012,Y(n),'blue45!88' if left<0 else 'clay45!92'))
        b.append(line(X(0),Y(0)-.085,X(0),Y(top),'ink,line width=.5pt'))
        for t in np.arange(-int(-lo//gap)*gap,hi+.1,gap):
            b.append(node(X(t),-.17,'$%d$'%t,'ptick','slate45'))
        b.append(node(X((lo+hi)/2),-.63,'Change in '+unit))
    save('inversion50',b)

def fig2():
    b=[]
    tags=list(a.names)
    labels=['Qwen2.5','Qwen2.5','Qwen3','Mistral','Llama 3']
    weights=['1.5B','7B','8B','7B','8B']
    for j,(key,quantity) in enumerate([('kl','Vocabulary KL'),('loss','Next-token loss')]):
        x0=8.87*j
        X=lambda i:x0+1.51+i*1.47
        Y=lambda v:v*2.36/128
        b.append(node(x0,3.15,r'\textbf{('+chr(97+j)+') '+quantity+'}',"phead",'black','west'))
        for k,(alt,c) in enumerate([('MSE','blue45'),('Flat','clay45')]):
            x=x0+4.1+k*2.24
            b.append(rect(x,3.04,x+.25,3.26,c))
            b.append(node(x+.37,3.15,'vs. '+alt,'pbody','ink','west'))
        for t in [0,32,64,96,128]:
            b.append(node(x0+.61,Y(t),str(t),'ptick','slate45','east'))
            b.append(line(x0+.72,Y(t),x0+8.17,Y(t),'axis45' if not t else ('steel45,line width=.45pt,densely dashed' if t==64 else 'rule45')))
        for i,tag in enumerate(tags):
            z=a.scores[tag,'Short']
            x=X(i)
            b.append(node(x,-.26,labels[i],'pbody'))
            b.append(node(x,-.62,weights[i],'ptick','slate45'))
            for k,(alt,c) in enumerate([('MSE','blue45'),('Flat','clay45')]):
                n=int(sum(z[alt,key]>z['Paired',key]))
                u=x+(.28 if k else -.28)
                b.append(rect(u-.258,0,u+.258,Y(n),c))
                b.append(node(u,Y(n)+.16,str(n),'ptick',c))
    save('wins50',b)

if __name__=='__main__':
    a.audit()
    fig1()
    fig2()
