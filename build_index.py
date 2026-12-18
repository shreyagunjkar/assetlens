import argparse,subprocess,sys
import numpy as np
from common import project,read,write,digest
encoding=read('artifacts/encoding.jsonl')[0]
assert encoding['assets_sha256']==digest('data/assets.jsonl')
assert encoding['queries_sha256']==digest('data/queries.jsonl')
p=argparse.ArgumentParser();p.add_argument('--checkpoint');p.add_argument('--hnsw',action='store_true');a=p.parse_args()
x=project(np.load('artifacts/gallery.npy'),a.checkpoint);q=project(np.load('artifacts/queries.npy'),a.checkpoint)
queries=read('data/queries.jsonl');q=q[[i for i,r in enumerate(queries) if r['split']=='val']]
np.save('artifacts/index-vectors.npy',x);np.save('artifacts/benchmark-queries.npy',q)
subprocess.run([sys.executable,'faiss_worker.py','--build']+(['--hnsw'] if a.hnsw else []),check=True)
if not a.hnsw:
    write('artifacts/index-config.jsonl',[dict(checkpoint=a.checkpoint,checkpoint_sha=digest(a.checkpoint) if a.checkpoint else None,
        index_sha=digest('artifacts/flat.faiss'),assets_sha=digest('data/assets.jsonl'))])
