import re,unittest
from pathlib import Path
class RuntimeManifestTest(unittest.TestCase):
    def test_inference_dependencies_declared(self):
        normalize=lambda name:re.sub(r'[-_.]+','-',name).lower()
        declared={normalize(line.split('==')[0]) for line in Path('requirements-runtime.txt').read_text().splitlines() if line and not line.startswith('#')}
        required={'open-clip-torch','torch','torchvision','faiss-cpu','numpy','pillow','requests','fastapi','uvicorn','streamlit','python-multipart','psutil','threadpoolctl','huggingface-hub'}
        self.assertEqual(required-declared,set(),f'Missing deployed dependencies: {required-declared}')
        self.assertEqual(Path('requirements.txt').read_text(),Path('requirements-runtime.txt').read_text())
if __name__=='__main__':unittest.main()
