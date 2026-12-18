"""Resumable collection from public Objaverse metadata and LVIS annotations."""
import argparse, concurrent.futures as cf, gzip, hashlib, io, json, random, time
from pathlib import Path
import requests
from PIL import Image
BASE='https://huggingface.co/datasets/allenai/objaverse/resolve/main/'
def rows(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()] if Path(path).exists() else []
def save(path,data):
    tmp=Path(str(path)+'.tmp'); tmp.write_text(''.join(json.dumps(x)+'\n' for x in data)); tmp.replace(path)
def getjson(name):
    path=Path('data/cache')/name; path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        for retry in range(3):
            try:
                r=requests.get(BASE+name,timeout=90); r.raise_for_status(); tmp=Path(str(path)+'.tmp'); tmp.write_bytes(r.content); tmp.replace(path); break
            except requests.RequestException:
                if retry==2: raise
                time.sleep(retry+1)
    with gzip.open(path,'rt') as f: return json.load(f)
def main():
    p=argparse.ArgumentParser(); p.add_argument('--n',type=int,default=6000); p.add_argument('--workers',type=int,default=16); p.add_argument('--shards',type=int,default=40); a=p.parse_args()
    Path('data/images').mkdir(parents=True,exist_ok=True)
    lvis=getjson('lvis-annotations.json.gz'); labels={}
    for cat,uids in lvis.items():
        for uid in uids: labels.setdefault(uid,[]).append(cat)
    existing=rows('data/assets.jsonl'); byid={r['asset_id']:r for r in existing}; failures=rows('data/download_failures.jsonl')
    def download(pair):
        uid,m=pair
        try:
            previews=m.get('thumbnails',{}).get('images',[])
            if m.get('license') not in {'by','cc0'} or not previews or m.get('isAgeRestricted'): return None
            preview=min(previews,key=lambda x:abs(x.get('width',512)-512))
            r=requests.get(preview['url'],timeout=15); r.raise_for_status()
            if len(r.content)>20_000_000: raise ValueError('too large')
            im=Image.open(io.BytesIO(r.content)).convert('RGB'); im.thumbnail((512,512))
            if min(im.size)<32: raise ValueError('tiny preview')
            path=f'data/images/{uid}.jpg'; im.save(path,quality=95)
            creator=m.get('user',{}).get('username',uid)
            return dict(asset_id=uid,group_id=uid,split='unassigned',categories=sorted(labels[uid]),
                name=m.get('name',''),metadata=' '.join([m.get('name',''),m.get('description',''),' '.join(t['name'] for t in m.get('tags',[]))]),
                image=path,pixel_sha256=hashlib.sha256(im.tobytes()).hexdigest(),
                phash= ''.join(f'{v:02x}' for v in im.resize((8,8)).convert('L').tobytes()),
                license=m['license'],creator=creator,creator_url=m.get('user',{}).get('profileUrl'),
                source=m.get('viewerUrl',f'https://sketchfab.com/3d-models/{uid}'),
                thumbnail_url=preview['url'],downloaded_at=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        except Exception as e: return {'error':str(e),'asset_id':uid}
    for start in range(0,a.shards,4):
        with cf.ThreadPoolExecutor(max_workers=4) as pool:
            shards=list(pool.map(getjson,[f'metadata/000-{i:03d}.json.gz' for i in range(start,min(start+4,a.shards))]))
        candidates=[(u,m) for shard in shards for u,m in shard.items() if u in labels and u not in byid]
        random.Random(42+start).shuffle(candidates)
        with cf.ThreadPoolExecutor(max_workers=a.workers) as pool:
            for result in pool.map(download,candidates):
                if result and 'error' in result: failures.append(result)
                elif result: byid[result['asset_id']]=result
        save('data/assets.jsonl',sorted(byid.values(),key=lambda r:r['asset_id'])); save('data/download_failures.jsonl',failures)
        print(f'shards through {start+len(shards)}: assets={len(byid)}, failures={len(failures)}',flush=True)
        if len(byid)>=a.n: break
    if len(byid)<5000: raise RuntimeError('Fewer than 5000 valid assets; increase --shards and rerun')
if __name__=='__main__': main()
