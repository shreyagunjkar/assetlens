"""Validation selection precedes one final test pass. Resumable per run."""
import json,os,shutil,subprocess,sys
from pathlib import Path
import pandas as pd
os.environ['MLFLOW_DISABLE_AGENT_HINT']='1'
def run(*args, sentinel=None):
    if sentinel and Path(sentinel).exists(): return
    print('RUN',*args,flush=True); subprocess.run([sys.executable,*args],check=True)
for method in ('tfidf','clip'):
    run('evaluate.py','--method',method,'--split','val',sentinel=f'results/{method}-val/summary.csv')
configs=[('rank64',64,.07,42),('rank16',16,.07,42),('temp002',64,.02,42),('seed43',64,.07,43),('seed44',64,.07,44)]
for name,rank,temp,seed in configs:
    ck=f'artifacts/{name}.pt'
    run('train.py','--rank',str(rank),'--temperature',str(temp),'--seed',str(seed),'--epochs','15','--output',ck,sentinel=ck)
    run('evaluate.py','--method','adapter','--split','val','--checkpoint',ck,'--name',name+'-val',sentinel=f'results/{name}-val/summary.csv')
# Select configuration using validation text MRR only; include frozen CLIP as a candidate.
choices={'clip':float(pd.read_csv('results/clip-val/summary.csv',index_col=0).loc['text','mrr'])}
for name in ('rank64','rank16','temp002'):
    choices[name]=float(pd.read_csv(f'results/{name}-val/summary.csv',index_col=0).loc['text','mrr'])
winner=max(choices,key=choices.get)
selection=dict(criterion='validation_text_mrr',scores=choices,winner=winner,checkpoint=None if winner=='clip' else f'artifacts/{winner}.pt')
Path('artifacts/selection.json').write_text(json.dumps(selection,indent=2))
for method in ('tfidf','clip'):
    run('evaluate.py','--method',method,'--split','test',sentinel=f'results/{method}-test/summary.csv')
for name,_,_,_ in configs:
    run('evaluate.py','--method','adapter','--split','test','--checkpoint',f'artifacts/{name}.pt','--name',name+'-test',sentinel=f'results/{name}-test/summary.csv')
args=['build_index.py']+(['--checkpoint',selection['checkpoint']] if selection['checkpoint'] else [])
run(*args); run(*args,'--hnsw')
print('SELECTED',selection,flush=True)
