import hashlib,json,zipfile
from pathlib import Path
out=Path('release');out.mkdir(exist_ok=True)
files=[Path('data/assets.jsonl'),Path('data/queries.jsonl'),Path('artifacts/index-config.jsonl'),Path('artifacts/flat.faiss'),Path('artifacts/selection.json')]
files+=sorted(Path('data/images').glob('*.jpg'))+sorted(Path('data/references').glob('*.png'))
files+=sorted(Path('artifacts').glob('*.pt'))+sorted(Path('artifacts').glob('*.npy'))+[Path('artifacts/encoding.jsonl'),Path('artifacts/gallery-manifest.sha256')]
with zipfile.ZipFile(out/'bundle.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as archive:
    for file in files:archive.write(file,file.as_posix())
sha=hashlib.sha256((out/'bundle.zip').read_bytes()).hexdigest();(out/'bundle.sha256').write_text(sha+'  bundle.zip\n')
print('Bundle', (out/'bundle.zip').stat().st_size,'bytes',sha)
