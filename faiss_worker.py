"""FAISS-only process: never imports torch or common."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np,faiss,psutil
faiss.omp_set_num_threads(1)
p=argparse.ArgumentParser(); p.add_argument('--index'); p.add_argument('--build',action='store_true'); p.add_argument('--hnsw',action='store_true'); a=p.parse_args()
if a.build:
    x=np.load('artifacts/index-vectors.npy'); q=np.load('artifacts/benchmark-queries.npy')
    before=psutil.Process().memory_info().rss; t=time.perf_counter()
    index=faiss.IndexHNSWFlat(x.shape[1],32,faiss.METRIC_INNER_PRODUCT) if a.hnsw else faiss.IndexFlatIP(x.shape[1])
    if a.hnsw: index.hnsw.efConstruction=100; index.hnsw.efSearch=64
    index.add(x); build=time.perf_counter()-t; rss_after=psutil.Process().memory_info().rss
    exact=faiss.IndexFlatIP(x.shape[1]);exact.add(x);_,reference=exact.search(q,10)
    for row in q[:20]: index.search(row[None],10)
    times=[]
    for i in range(max(200,len(q))):
        row=q[i%len(q)][None]; t=time.perf_counter_ns();index.search(row,10);times.append((time.perf_counter_ns()-t)/1e6)
    _,approx=index.search(q,10);name='hnsw' if a.hnsw else 'flat';path=f'artifacts/{name}.faiss';faiss.write_index(index,path)
    report=dict(n=len(x),dim=x.shape[1],threads=1,build_seconds=build,p50_ms=float(np.percentile(times,50)),p95_ms=float(np.percentile(times,95)),
        serialized_bytes=Path(path).stat().st_size,index_rss_delta_bytes=rss_after-before,process_rss_bytes=rss_after,
        ann_overlap_at10=float(np.mean([len(set(u)&set(v))/10 for u,v in zip(reference,approx)])))
    Path(f'artifacts/{name}-benchmark.json').write_text(json.dumps(report,indent=2));print(report)
else:
    index=faiss.read_index(a.index);print(json.dumps({'ready':True,'assets':index.ntotal}),flush=True)
    for line in sys.stdin:
        try:
            request=json.loads(line);q=np.array(request['vector'],dtype='float32');d,i=index.search(q,min(request['k'],index.ntotal))
            print(json.dumps({'scores':d.tolist(),'positions':i.tolist()}),flush=True)
        except Exception as e: print(json.dumps({'error':str(e)}),flush=True)
