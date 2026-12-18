"""Independent, software-rendered views of public geometry. No indexed pixels reused."""
import argparse,concurrent.futures as cf,gzip,json,math,random
from pathlib import Path
import requests,numpy as np,trimesh
from PIL import Image,ImageDraw
from common import read,write
p=argparse.ArgumentParser(); p.add_argument('--per-split',type=int,default=50); a=p.parse_args()
assets=read('data/assets.jsonl'); queries=[q for q in read('data/queries.jsonl') if q['modality']=='text']
index={}
for shard in sorted(Path('data/cache/metadata').glob('*.gz')):
    with gzip.open(shard,'rt') as f: meta=json.load(f)
    for uid,m in meta.items():
        size=m.get('archives',{}).get('glb',{}).get('size',10**12)
        if size and size<8_000_000 and m.get('faceCount',0)<60000:
            index[uid]=(shard.name.removesuffix('.json.gz'),size)
Path('data/references').mkdir(exist_ok=True); Path('data/geometry').mkdir(exist_ok=True)
def render(r):
    uid=r['asset_id']; output=Path(f'data/references/{uid}.png'); meshpath=Path(f'data/geometry/{uid}.glb')
    try:
        if not output.exists():
            if not meshpath.exists():
                shard,_=index[uid]; url=f'https://huggingface.co/datasets/allenai/objaverse/resolve/main/glbs/{shard}/{uid}.glb'
                response=requests.get(url,timeout=45); response.raise_for_status(); meshpath.write_bytes(response.content)
            scene=trimesh.load(meshpath,force='scene'); mesh=scene.to_mesh()
            if len(mesh.faces)<4 or len(mesh.faces)>100000: raise ValueError('unsuitable geometry complexity')
            vertices=np.array(mesh.vertices,dtype=float); vertices-=vertices.mean(axis=0)
            # Fixed oblique camera, independent from source preview settings.
            az=.73; el=.44
            rz=np.array([[math.cos(az),-math.sin(az),0],[math.sin(az),math.cos(az),0],[0,0,1]])
            rx=np.array([[1,0,0],[0,math.cos(el),-math.sin(el)],[0,math.sin(el),math.cos(el)]])
            v=vertices@rz.T@rx.T; xy=v[:,:2]; span=np.ptp(xy,axis=0).max()
            if span<1e-8: raise ValueError('degenerate mesh')
            xy=(xy-(xy.min(0)+xy.max(0))/2)/span*410+256; xy[:,1]=512-xy[:,1]
            try: colors=mesh.visual.to_color().face_colors[:,:3]
            except Exception: colors=np.tile([160,175,190],(len(mesh.faces),1))
            if len(colors)!=len(mesh.faces): colors=np.tile([160,175,190],(len(mesh.faces),1))
            normals=np.array(mesh.face_normals)@rz.T@rx.T
            shading=.45+.55*np.abs(normals@np.array([.25,.35,.902]))
            colors=np.clip(colors*shading[:,None],0,255).astype('uint8')
            im=Image.new('RGB',(512,512),(245,245,245)); draw=ImageDraw.Draw(im)
            for fi in np.argsort(v[mesh.faces,2].mean(1)):
                draw.polygon([tuple(p) for p in xy[mesh.faces[fi]]],fill=tuple(colors[fi]))
            im.resize((256,256),Image.Resampling.LANCZOS).save(output)
        return dict(query_id=f'image-{uid}',group_id=f'category-{r["categories"][0]}',split=r['split'],modality='image',image=str(output),
            category=r['categories'][0],positives=[uid],exclude_ids=[],label_source='source_geometry_identity',task='instance_retrieval',
            render_protocol='orthographic software painter renderer; fixed oblique camera; flat face colors; no indexed pixels reused')
    except Exception as e: return dict(error=str(e),asset_id=uid)
failures=[]
for split in ('val','test'):
    candidates=[r for r in assets if r['split']==split and r['asset_id'] in index]
    random.Random(42).shuffle(candidates); done=[]
    for start in range(0,len(candidates),a.per_split):
        with cf.ThreadPoolExecutor(max_workers=4) as pool:
            for q in pool.map(render,candidates[start:start+a.per_split]):
                if 'error' in q: failures.append(q)
                else: done.append(q)
        if len(done)>=a.per_split: break
    queries+=done[:a.per_split]; print(split,'rendered',len(done[:a.per_split]),flush=True)
write('data/queries.jsonl',queries); write('data/render_failures.jsonl',failures)
