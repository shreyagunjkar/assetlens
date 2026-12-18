import argparse, json, time
from pathlib import Path
import requests
import numpy as np
from common import read
p=argparse.ArgumentParser(); p.add_argument('--url',default='http://127.0.0.1:8000'); a=p.parse_args()
queries=[q for q in read('data/queries.jsonl') if q['split']=='val']
results={}
for mode in ('text','image'):
    subset=[q for q in queries if q['modality']==mode]
    if not subset: continue
    times=[]; server=[]
    for i in range(220):
        q=subset[i%len(subset)]; start=time.perf_counter()
        if mode=='text': r=requests.post(a.url+'/search/text',json={'text':q['text'],'k':10},timeout=120)
        else:
            with open(q['image'],'rb') as f: r=requests.post(a.url+'/search/image',files={'file':f},timeout=120)
        r.raise_for_status()
        if i>=20:
            times.append((time.perf_counter()-start)*1000); server.append(r.json()['server_ms'])
    results[mode]={'client_p50_ms':float(np.percentile(times,50)),'client_p95_ms':float(np.percentile(times,95)),
        'server_p95_ms':float(np.percentile(server,95)),'requests':len(times),'concurrency':1}
results['health']=requests.get(a.url+'/health',timeout=30).json()
Path('results').mkdir(exist_ok=True)
Path('results/api-benchmark.json').write_text(json.dumps(results,indent=2)); print(results)
