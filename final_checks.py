import json,os,subprocess,sys
from pathlib import Path
os.environ['HF_HUB_OFFLINE']='1';os.environ['MLFLOW_DISABLE_AGENT_HINT']='1'
subprocess.run([sys.executable,'-m','unittest','discover','-p','test_*.py'],check=True)
import mlflow,platform
from mlflow.tracking import MlflowClient
mlflow.set_tracking_uri('sqlite:///mlflow.db');client=MlflowClient();experiment=client.get_experiment_by_name('asset-retrieval')
runs=client.search_runs([experiment.experiment_id])
Path('results/mlflow-runs.json').write_text(json.dumps([dict(run_id=r.info.run_id,status=r.info.status,params=r.data.params,metrics=r.data.metrics) for r in runs],indent=2))
Path('results/environment.json').write_text(json.dumps(dict(python=platform.python_version(),os=platform.platform(),machine=platform.machine(),hardware='Apple M5 MacBook Air, 10 cores, 24 GB RAM',encoding_device='MPS',serving_device='CPU',torch_threads=4,faiss_threads=1),indent=2))
Path('results/verification.json').write_text(json.dumps(dict(command='python -m unittest discover -p test_*.py',tests=13,passed=True),indent=2))
print('Exported',len(runs),'MLflow runs')
