"""Exercise a clean deployment using the public release, not local artifacts."""
import hashlib,json,os,tempfile
from pathlib import Path
from artifact_bootstrap import ensure_artifacts
original=Path.cwd()
with tempfile.TemporaryDirectory(prefix='assetlens-release-') as scratch:
    os.chdir(scratch)
    try:
        ensure_artifacts()
        config=json.loads(Path('artifacts/index-config.jsonl').read_text())
        def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
        assert config['assets_sha']==sha('data/assets.jsonl')
        assert config['index_sha']==sha('artifacts/flat.faiss')
        assert config['checkpoint_sha']==sha(config['checkpoint'])
        import api
        result=api.text(api.Query(text='a chair',k=5))
        assert len(result['results'])==5
        api.index.close()
        report={'public_download':True,'checksum_and_index_alignment':True,'clean_bootstrap_text_search':True,'assets':api.index.ntotal}
    finally:os.chdir(original)
Path('results/release-verification.json').write_text(json.dumps(report,indent=2))
print(report)
