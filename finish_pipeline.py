import os,subprocess,sys
os.environ['MLFLOW_DISABLE_AGENT_HINT']='1'
os.environ['HF_HUB_OFFLINE']='1'
for command in [('encode.py','--batch','64'),('validate.py',),('experiments.py',)]:
    subprocess.run([sys.executable,*command],check=True)
