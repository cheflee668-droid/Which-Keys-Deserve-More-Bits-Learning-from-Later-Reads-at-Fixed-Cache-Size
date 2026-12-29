"""Fetch only the hash-verified upstream files needed for a GPU replication."""
from pathlib import Path
from urllib.request import urlopen
import hashlib
ROOT=Path(__file__).resolve().parent/'public39'
ROOT.mkdir(exist_ok=True)
FILES={'data_synthetic_constants.py': ('6296e901d495ec6200dc3f68993ea13d8282e3c0dbe1a8c47967f111105d1fde', 'NVIDIA/RULER/main/scripts/data/synthetic/constants.py'), 'data_synthetic_niah.py': ('53f2e2e0c61607d3814303c7f22b2f419fd004eb3bfe92a00ecf811e31aa8451', 'NVIDIA/RULER/main/scripts/data/synthetic/niah.py'), 'data_synthetic_variable_tracking.py': ('9aac483420e158d116ab63fc43b9606bdb284ac0c053288c30776d5c365530e5', 'NVIDIA/RULER/main/scripts/data/synthetic/variable_tracking.py'), 'eval_synthetic_constants.py': ('6740467c17b8dc06b6b30f4f97e54ce8de81db0dd879f1538d0b6b5727f4bd5f', 'NVIDIA/RULER/main/scripts/eval/synthetic/constants.py'), 'synthetic.yaml': ('34bc71dcacdc41a829a170f04b528fbf48d62c616338005ab4991680fbf8cb0b', 'NVIDIA/RULER/main/scripts/synthetic.yaml'), 'hqq_optimize.py': ('c3cadc3332d0c0ae172f347cb244ccc126ebae861160ad0dcab8e76dd4915a64', 'mobiusml/hqq/master/hqq/core/optimize.py'), 'new_pack.py': ('3678af0e34a0ba18e5d80a4128acf11d4070667c800a15540a16d07253a4f75e', 'jy-yuan/KIVI/main/quant/new_pack.py')}
if __name__=='__main__':
    for name,(digest,source) in FILES.items():
        target=ROOT/name
        url='https://raw.githubusercontent.com/'+source
        if target.exists():data=target.read_bytes()
        else:
            with urlopen(url,timeout=90) as request:data=request.read()
        if hashlib.sha256(data).hexdigest()!=digest:raise ValueError(f'Expected {digest} for {url}. Locate that revision in the upstream history.')
        if not target.exists():target.write_bytes(data)
        print('verified',name,digest)
