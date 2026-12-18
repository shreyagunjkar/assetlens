"""Freeze a public-label category benchmark; no human annotations are claimed."""
import hashlib,json,random
from collections import defaultdict,Counter
from pathlib import Path
from PIL import Image,ImageStat
from common import read,write
assets=read('data/assets.jsonl'); parent={r['categories'][0]:r['categories'][0] for r in assets}
def find(x):
    while parent[x]!=x: parent[x]=parent[parent[x]]; x=parent[x]
    return x
def union(a,b): parent[find(a)]=find(b)
signatures={}; duplicates=[]; kept=[]; exact=set()
for r in assets:
    if r['pixel_sha256'] in exact:
        duplicates.append(dict(asset_id=r['asset_id'],reason='exact_pixel_duplicate')); continue
    exact.add(r['pixel_sha256'])
    with Image.open(r['image']) as im:
        gray=im.convert('L'); vals=list(gray.resize((8,8)).getdata()); avg=sum(vals)/64
        ah=sum(int(v>avg)<<i for i,v in enumerate(vals))
        px=list(gray.resize((9,8)).getdata()); dh=sum(int(px[y*9+x]>px[y*9+x+1])<<(y*8+x) for y in range(8) for x in range(8))
        if ImageStat.Stat(gray).stddev[0]<3:
            duplicates.append(dict(asset_id=r['asset_id'],reason='nearly_blank')); continue
    signature=f'{ah:016x}{dh:016x}'; r['perceptual_signature']=signature
    if signature in signatures:
        other=signatures[signature]; union(r['categories'][0],other['categories'][0])
        r['group_id']=other['asset_id']
        duplicates.append(dict(asset_id=r['asset_id'],candidate_duplicate=other['asset_id'],reason='matching_ahash_and_dhash',review_status='automated_conservative_group'))
    else: signatures[signature]=r; r['group_id']=r['asset_id']
    kept.append(r)
components=defaultdict(list)
for category in parent: components[find(category)].append(category)
keys=sorted(components); random.Random(42).shuffle(keys)
splitmap={cat:('train' if i<len(keys)*.7 else 'val' if i<len(keys)*.8 else 'test') for i,key in enumerate(keys) for cat in components[key]}
for r in kept: r['split']=splitmap[r['categories'][0]]
write('data/assets.jsonl',kept); write('data/duplicate_audit.jsonl',duplicates)
bycat=defaultdict(list)
for r in kept: bycat[r['categories'][0]].append(r['asset_id'])
queries=[]
templates=['a 3D model of a {name}','find a {name}','a rendered {name} object']
for category,uids in sorted(bycat.items()):
    if len(uids)<5: continue
    for i,template in enumerate(templates):
        queries.append(dict(query_id=f'text-{category}-{i}',group_id=f'category-{category}',split=splitmap[category],
            modality='text',text=template.format(name=category.replace('_',' ').replace('(',' ').replace(')',' ')),
            category=category,positives=sorted(uids),exclude_ids=[],label_source='objaverse-lvis-category',
            task='category_retrieval',annotation_status='public_labels_not_human_attribute_judgments'))
write('data/queries.jsonl',queries)
report=dict(assets=len(kept),categories=len(bycat),queries=len(queries),query_splits=dict(Counter(q['split'] for q in queries)),
    assets_splits=dict(Counter(r['split'] for r in kept)),removed_or_grouped=len(duplicates),
    protocol='category-disjoint split; full fixed gallery; public LVIS category labels; automatic prompts',
    limitations=['No human attribute judgments','Perceptual signatures do not guarantee full family deduplication','Public category annotations may be noisy'])
Path('results').mkdir(exist_ok=True); Path('results/dataset.json').write_text(json.dumps(report,indent=2)); print(report)
