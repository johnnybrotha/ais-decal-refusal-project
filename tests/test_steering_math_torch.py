import unittest
try:
    import torch
except ImportError:
    torch=None
from stat198.benign_steering import addition,author_scores

@unittest.skipIf(torch is None,'Checked on GPU host before model loading')
class AdditionMathTests(unittest.TestCase):
    def test_addition_applies_to_every_token_and_hook_is_removed(self):
        block=torch.nn.Identity();x=torch.zeros((2,3,4));v=torch.tensor([1.,2.,3.,4.])
        with addition(block,v):
            self.assertTrue(torch.equal(block(x),v.expand_as(x)))
        self.assertTrue(torch.equal(block(x),x))
    def test_first_token_score_matches_authors_formula(self):
        logits=torch.zeros((1,235286),dtype=torch.float64)
        logits[0,235285]=20
        score,p=author_scores(logits)
        expected=torch.log(p+1e-8)-torch.log(1-p+1e-8)
        self.assertTrue(torch.equal(score,expected))
        self.assertGreater(p.item(),.5)
