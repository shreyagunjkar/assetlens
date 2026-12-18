import unittest
from metrics import score
class MetricsTest(unittest.TestCase):
    def test_multiple_positives(self):
        s=score(["x","a","y","b"],["a","b"])
        self.assertEqual(s["recall@1"],0)
        self.assertEqual(s["recall@5"],1)
        self.assertEqual(s["mrr"],.5)
    def test_missing_positive(self):
        self.assertEqual(score(["a"],["a","b"])["recall@1"],.5)
    def test_no_match(self):
        self.assertEqual(score(["x"],["a"])["mrr"],0)
if __name__=="__main__": unittest.main()
