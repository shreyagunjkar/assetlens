import json,os,subprocess,sys,time
from pathlib import Path
import requests
os.environ['HF_HUB_OFFLINE']='1';os.environ['MLFLOW_DISABLE_AGENT_HINT']='1'
def run(*args): subprocess.run([sys.executable,*args],check=True)
run('report.py')
start=time.perf_counter();run('-m','unittest','discover','-p','test_*.py')
Path('results/verification.json').write_text(json.dumps(dict(command='python -m unittest discover -p test_*.py',passed=True,seconds=time.perf_counter()-start),indent=2))
log=open('results/api.log','w');server=subprocess.Popen([sys.executable,'-m','uvicorn','api:app','--host','127.0.0.1','--port','8000'],stdout=log,stderr=log)
try:
    start=time.perf_counter()
    for _ in range(120):
        if server.poll() is not None: raise RuntimeError(Path('results/api.log').read_text())
        try:
            if requests.get('http://127.0.0.1:8000/health',timeout=1).ok:break
        except requests.RequestException:pass
        time.sleep(.5)
    else: raise RuntimeError('API did not become ready')
    Path('results/warm-cache-startup.json').write_text(json.dumps(dict(seconds=time.perf_counter()-start,model_cache='present; not cold model download'),indent=2))
    run('benchmark_api.py')
finally: server.terminate();server.wait(timeout=15);log.close()
