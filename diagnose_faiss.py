import subprocess,sys
probes={
 'faiss_first':"import faiss,torch,numpy as np; torch.set_num_threads(4); faiss.omp_set_num_threads(1); i=faiss.IndexFlatIP(512); i.add(np.zeros((6000,512),dtype='float32')); print(i.search(np.zeros((1,512),dtype='float32'),3)[1])",
 'torch_first':"import torch; torch.set_num_threads(4); import faiss,numpy as np; faiss.omp_set_num_threads(1); i=faiss.IndexFlatIP(512); i.add(np.zeros((6000,512),dtype='float32')); print(i.search(np.zeros((1,512),dtype='float32'),3)[1])",
 'threadpool_control':"import faiss; from common import project; import numpy as np; faiss.omp_set_num_threads(1); x=project(np.load('artifacts/gallery.npy'),'artifacts/rank16.pt'); i=faiss.IndexFlatIP(512); i.add(x); print(i.search(x[:1],3)[1])"
}
for name,code in probes.items():
 r=subprocess.run([sys.executable,'-c',code],capture_output=True,text=True); print(name,r.returncode,r.stdout,r.stderr,flush=True)
