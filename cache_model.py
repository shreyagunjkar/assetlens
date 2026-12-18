import json
from pathlib import Path
from common import load_clip, MODEL, PRETRAINED, digest
model,_,_=load_clip()
root=Path('artifacts'); root.mkdir(exist_ok=True)
cache=Path.home()/'.cache/huggingface/hub'
weights=[p for p in cache.rglob('*') if p.is_file() and p.stat().st_size>100_000_000]
(root/'model-provenance.json').write_text(json.dumps(dict(model=MODEL,pretrained=PRETRAINED,weights=[dict(path=str(p),sha256=digest(p)) for p in weights]),indent=2))
print('Model ready',flush=True)
