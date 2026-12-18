"""Fetch a checksum-verified release bundle when starting a clean deployment."""
import hashlib,io,os,zipfile
from pathlib import Path
import requests
DEFAULT='https://github.com/shreyagunjkar/assetlens/releases/download/data-v1'
def ensure_artifacts():
    if Path('artifacts/flat.faiss').exists() and Path('data/assets.jsonl').exists(): return
    base=os.environ.get('ASSETLENS_RELEASE_URL',DEFAULT)
    expected=requests.get(base+'/bundle.sha256',timeout=30); expected.raise_for_status()
    response=requests.get(base+'/bundle.zip',timeout=300); response.raise_for_status()
    if hashlib.sha256(response.content).hexdigest()!=expected.text.split()[0]: raise RuntimeError('Artifact checksum mismatch')
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        root=Path.cwd().resolve()
        for item in archive.infolist():
            dest=(root/item.filename).resolve()
            if not dest.is_relative_to(root) or item.file_size>200_000_000: raise RuntimeError('Unsafe artifact entry')
        archive.extractall(root)
