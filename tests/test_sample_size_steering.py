import unittest
import torch
from stat198.sample_size_steering import match_length

class EqualLengthTests(unittest.TestCase):
    def test_preserves_orientation_and_matches_full_length(self):
        vector=torch.arange(1,2049,dtype=torch.float64)
        output=match_length(vector,10.06118264623392)
        self.assertAlmostEqual(output.norm().item(),10.06118264623392,places=12)
        self.assertTrue(torch.allclose(output/output.norm(),vector/vector.norm(),atol=1e-15,rtol=1e-14))
    def test_rejects_zero_nonfinite_or_wrong_shape(self):
        for vector,target in [(torch.zeros(2048),10),(torch.full((2048,),float('nan')),10),(torch.ones(2),10),(torch.ones(2048),0),(torch.ones(2048),float('inf'))]:
            with self.assertRaises(ValueError):match_length(vector,target)
