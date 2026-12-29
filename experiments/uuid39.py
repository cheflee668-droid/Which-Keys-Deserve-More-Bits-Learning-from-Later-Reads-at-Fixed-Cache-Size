"""Distinguish an intact distractor, a novel identifier, and a format failure."""
import re,csv,json,hashlib
from pathlib import Path
dst=Path('measure39')
pat=re.compile(r'[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}',re.I)
out=[]
for size,shards in [(8192,1),(32768,2)]:
    for s in range(shards):
        path=Path(f'data39/mini_{s}_{size}_niah_multikey_3/niah_multikey_3/validation.jsonl')
        prompts=[json.loads(line) for line in path.read_text().splitlines()]
        with (dst/f'mini_{size}_niah_multikey_3_{s}of{shards}.csv').open() as f:
            for row in csv.DictReader(f):
                j=int(row['item'])
                ex=prompts[j]
                text=ex['input']+ex['answer_prefix']
                assert hashlib.sha256(text.encode()).hexdigest()==row['sha']
                target=ex['outputs'][0].lower()
                assert json.loads(row['answers'])==[target]
                pred=json.loads(row['generated']).lower()
                words=pat.findall(pred)
                answers=set(t.lower() for t in re.findall(r'is: ('+pat.pattern+r')',text,re.I))
                assert target in answers
                hit=target in pred
                assert int(hit)==float(row['score'])
                category='target' if hit else 'distractor' if any(w in answers for w in words) else 'key' if any(w in text.lower() for w in words) else 'novel' if words else 'malformed'
                out.append(dict(size=size,item=j,sha=row['sha'],mode=row['mode'],records=len(answers),category=category))
assert len(out)==384
with (dst/'mini_copy39.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
