"""Cross the axis and action objectives in independent decoder passes."""
import replay21 as e
from choose21 import getplans,pool,train
import sys
def crossed(rows):
    plans=getplans(rows)
    cal=pool(rows,lambda z:train(z,'16'))
    for key,start,metric in [('axes','fit16','m'),('acts','mse16','d')]:
        plans[key]={h:a[0]+str(min(range(10),key=lambda j:cal[h][a[0]][metric+str(j)])) for h,a in plans[start].items()}
    return plans
if __name__=='__main__':
    e.getplans=crossed
    tag,path=sys.argv[1].split('=',1)
    if 'short' in sys.argv:e.run(tag,path,'text','cross',['axes','acts'])
    if 'long' in sys.argv:e.run(tag,path,'stream','tensor',['konly','vonly'])

