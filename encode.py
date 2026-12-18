import argparse,time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from common import read,load_clip,seed,write,digest,MODEL,PRETRAINED
p=argparse.ArgumentParser(); p.add_argument('--batch',type=int,default=64); p.add_argument('--device',default='mps' if torch.backends.mps.is_available() else 'cpu'); a=p.parse_args()
seed(); torch.set_num_threads(4); assets=read('data/assets.jsonl'); queries=read('data/queries.jsonl')
model,transform,tokenize=load_clip(); model=model.to(a.device)
Path('artifacts').mkdir(exist_ok=True)
@torch.inference_mode()
def images(paths):
    out=[]; start=time.perf_counter()
    for i in range(0,len(paths),a.batch):
        batch=[]
        for path in paths[i:i+a.batch]:
            with Image.open(path) as im: batch.append(transform(im.convert('RGB')))
        out.append(model.encode_image(torch.stack(batch).to(a.device),normalize=True).cpu().numpy())
        if i%640==0: print(f'encoded {min(i+a.batch,len(paths))}/{len(paths)} ({time.perf_counter()-start:.1f}s)',flush=True)
    return np.concatenate(out).astype('float32')
cache=Path('artifacts/gallery-manifest.sha256')
if cache.exists() and cache.read_text()==digest('data/assets.jsonl'):
    gallery=np.load('artifacts/gallery.npy')
else:
    gallery=images([r['image'] for r in assets]); np.save('artifacts/gallery.npy',gallery); cache.write_text(digest('data/assets.jsonl'))
query=np.zeros((len(queries),gallery.shape[1]),dtype='float32')
for mode in ('text','image'):
    positions=[i for i,q in enumerate(queries) if q['modality']==mode]
    if not positions: continue
    if mode=='image': query[positions]=images([queries[i]['image'] for i in positions])
    else:
        for start in range(0,len(positions),a.batch):
            idx=positions[start:start+a.batch]
            with torch.inference_mode(): query[idx]=model.encode_text(tokenize([queries[i]['text'] for i in idx]).to(a.device),normalize=True).cpu().numpy()
np.save('artifacts/queries.npy',query)
write('artifacts/encoding.jsonl',[dict(assets_sha256=digest('data/assets.jsonl'),queries_sha256=digest('data/queries.jsonl'),model=MODEL,pretrained=PRETRAINED,device=a.device)])
print('Embedding extraction complete',flush=True)
