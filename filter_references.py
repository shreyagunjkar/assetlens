import json
from pathlib import Path
import numpy as np,trimesh
from common import read,write
queries=read('data/queries.jsonl'); keep=[]; removed=[]
for q in queries:
    if q['modality']=='image':
        mesh=trimesh.load(Path('data/geometry')/(q['positives'][0]+'.glb'),force='scene').to_mesh()
        extents=np.array(mesh.extents)
        if min(extents)/max(extents)<.005:
            removed.append(dict(query_id=q['query_id'],reason='near_planar_geometry_not_reliable_independent_3d_view')); continue
    keep.append(q)
write('data/queries.jsonl',keep); write('data/reference_exclusions.jsonl',removed); print('Excluded',len(removed),'near-planar references')
