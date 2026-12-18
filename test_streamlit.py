import os,unittest
os.environ['HF_HUB_OFFLINE']='1'
from streamlit.testing.v1 import AppTest
class DemoTest(unittest.TestCase):
    def test_text_search(self):
        app=AppTest.from_file('demo.py').run(timeout=60)
        self.assertEqual(len(app.exception),0)
        app.text_input[0].set_value('a chair')
        app.button[0].click().run(timeout=60)
        self.assertEqual(len(app.exception),0)
        self.assertTrue(any('Top matches' in c.value for c in app.caption))
if __name__=='__main__':unittest.main()
