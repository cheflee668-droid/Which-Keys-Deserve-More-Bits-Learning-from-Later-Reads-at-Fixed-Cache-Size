"""Exploratory intervention after examining profiles of native loss by layer."""
from replay21 import sys
import replay21 as e
from choose21 import getplans
def restricted(rows):
    p=getplans(rows)
    n=max(key[0] for key in p['fit16'])+1
    assert n%4==0
    for side in 'kv':
        for first in [True,False]:
            label=side+('band' if first else 'rest')
            def selected(i):
                return ((i<n//4) if side=='k' else (i>=3*n//4))==first
            p[label]={h:(p['fit16'][h] if h[2]==side and selected(h[0]) else p['mse16'][h]) for h in p['fit16']}
    return p
if __name__=='__main__':
    e.getplans=restricted
    e.run(*sys.argv[1].split('=',1),'text','layers',['kband','krest','vband','vrest'])

