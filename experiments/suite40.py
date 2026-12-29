import sys,subprocess
from pathlib import Path
arg=sys.argv[1];tag=arg.split('=')[0]
for name in (sys.argv[2:] or ['fit','exam','math','tail']):
    if (Path('measure40')/(tag+'_'+('cost' if name=='fit' else name)+'40.csv')).exists():continue
    subprocess.run([sys.executable,'-u',name+'40.py' if name in ['tail','joint'] else 'score40.py',arg,name],check=True)
