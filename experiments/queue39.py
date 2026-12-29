import os,sys,subprocess,time
from pathlib import Path
tag=sys.argv[1].split('=')[0]
for task in sys.argv[2:]:
    out=Path('measure39')/(tag+'_'+task+'39.csv')
    if out.exists():continue
    call=['cover39.py',sys.argv[1],task] if task in ['exam','math','choice'] else [task+'39.py',sys.argv[1]]
    print('NEXT',tag,task,time.ctime(),flush=True)
    code=subprocess.call([sys.executable,'-u']+call)
    print('END',tag,task,code,time.ctime(),flush=True)
print('FINISHED',tag,flush=True)