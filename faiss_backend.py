"""Persistent FAISS worker avoids conflicting native runtimes on macOS."""
import atexit,json,subprocess,sys,threading
from pathlib import Path
class FaissClient:
    def __init__(self,path):
        self.process=subprocess.Popen([sys.executable,str(Path(__file__).with_name('faiss_worker.py')),'--index',path],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
        self.lock=threading.Lock();hello=json.loads(self.process.stdout.readline());self.ntotal=hello['assets'];atexit.register(self.close)
    def search(self,vector,k):
        with self.lock:
            if self.process.poll() is not None: raise RuntimeError('FAISS worker stopped')
            self.process.stdin.write(json.dumps({'vector':vector.tolist(),'k':k})+'\n');self.process.stdin.flush()
            reply=json.loads(self.process.stdout.readline())
            if 'error' in reply: raise RuntimeError(reply['error'])
            return reply['scores'],reply['positions']
    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try: self.process.wait(timeout=5)
            except subprocess.TimeoutExpired: self.process.kill();self.process.wait()
