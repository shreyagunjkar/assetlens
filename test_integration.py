"""Integration checks against real frozen artifacts, no test query tuning."""
import io,unittest
from fastapi.testclient import TestClient
from PIL import Image
import api
client=TestClient(api.app)
class APITest(unittest.TestCase):
    def test_health(self): self.assertGreaterEqual(client.get('/health').json()['assets'],5000)
    def test_text(self):
        r=client.post('/search/text',json={'text':'a chair','k':5}); self.assertEqual(r.status_code,200)
        self.assertEqual(len(r.json()['results']),5)
        self.assertEqual(len({x['asset_id'] for x in r.json()['results']}),5)
    def test_blank(self): self.assertEqual(client.post('/search/text',json={'text':'   '}).status_code,422)
    def test_invalid_k(self): self.assertEqual(client.post('/search/text',json={'text':'chair','k':0}).status_code,422)
    def test_invalid_image(self): self.assertEqual(client.post('/search/image',files={'file':('bad.jpg',b'bad')} ).status_code,400)
    def test_image(self):
        row=api.assets[0]
        with open(row['image'],'rb') as f: r=client.post('/search/image',files={'file':('asset.jpg',f,'image/jpeg')})
        self.assertEqual(r.status_code,200); self.assertEqual(len(r.json()['results']),10)
    def test_thumbnail(self):
        r=client.post('/search/text',json={'text':'a chair','k':1})
        self.assertEqual(client.get(r.json()['results'][0]['thumbnail']).status_code,200)
if __name__=='__main__': unittest.main()
