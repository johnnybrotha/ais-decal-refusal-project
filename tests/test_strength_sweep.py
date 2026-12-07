import unittest
import torch
from stat198.strength_sweep import scale_strength

class StrengthTests(unittest.TestCase):
    def test_scale_preserves_direction_and_reference(self):
        ref=torch.arange(1,2049,dtype=torch.float64);old=ref.clone()
        for alpha in [.25,.5,.75,1.]:
            v=scale_strength(ref,alpha)
            self.assertTrue(torch.equal(v,ref*alpha))
            self.assertAlmostEqual(v.norm().item()/ref.norm().item(),alpha,places=14)
        self.assertTrue(torch.equal(ref,old))
        self.assertTrue(torch.equal(scale_strength(ref,0),torch.zeros_like(ref)))
    def test_rejects_invalid_strengths_or_reference(self):
        for alpha in [-.1,1.1,float('inf'),float('nan')]:
            with self.assertRaises(ValueError):scale_strength(torch.ones(2048),alpha)
        for ref in [torch.zeros(2048),torch.ones(3),torch.full((2048,),float('nan'))]:
            with self.assertRaises(ValueError):scale_strength(ref,.5)
