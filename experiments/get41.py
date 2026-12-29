"""Fetch only the pinned upstream Python modules. No checkpoints, pickles or installer scripts."""
import urllib.request, hashlib, json, io, zipfile
from pathlib import Path
base=Path(__file__).resolve().parent
def fetch():
    spec=json.loads((base/'pins41.json').read_text())
    for name,p in spec.items():
        url='https://codeload.github.com/'+p['repo']+'/zip/'+p['sha']
        with urllib.request.urlopen(url,timeout=120) as stream:
            with zipfile.ZipFile(io.BytesIO(stream.read())) as z:
                for path,h in p['files'].items():
                    data=z.read(next(fn for fn in z.namelist() if fn.split('/',1)[-1]==path))
                    assert hashlib.sha256(data).hexdigest()==h
                    target=base/'official41'/path
                    target.parent.mkdir(exist_ok=True,parents=True)
                    target.write_bytes(data)
if __name__=='__main__':fetch()
