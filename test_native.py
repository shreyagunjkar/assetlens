import unittest
import numpy as np
from faiss_backend import FaissClient
class NativeTest(unittest.TestCase):
    def test_faiss_matches_numpy_with_torch_loaded(self):
        import torch
        x=np.load('artifacts/index-vectors.npy');client=FaissClient('artifacts/flat.faiss')
        try:
            q=x[:1];scores,indices=client.search(q,10);expected=np.sort((q@x.T)[0])[-10:][::-1]
            np.testing.assert_allclose(scores[0],expected,atol=1e-5)
            self.assertEqual(len(set(indices[0])),10)
        finally: client.close()
