import os,unittest
os.environ['HF_HUB_OFFLINE']='1'
from streamlit.testing.v1 import AppTest
class DemoTest(unittest.TestCase):
    def test_text_search(self):
        app=AppTest.from_file('demo.py').run(timeout=60)
        self.assertEqual(len(app.exception),0)
        app.text_input[0].set_value('a chair')
        next(b for b in app.button if b.key=='search_submit').click().run(timeout=60)
        self.assertEqual(len(app.exception),0)
        self.assertTrue(any('Top matches' in c.value for c in app.caption))
        next(b for b in app.button if b.key=='example_Wooden chair').click().run(timeout=60)
        self.assertEqual(len(app.exception),0)
        self.assertEqual(app.text_input[0].value,'a wooden chair')
        self.assertTrue(any('Top matches' in c.value for c in app.caption))
        next(b for b in app.button if b.key=='reset_search').click().run(timeout=60)
        self.assertEqual(len(app.exception),0)
        self.assertFalse(any('Top matches' in c.value for c in app.caption))
if __name__=='__main__':unittest.main()
