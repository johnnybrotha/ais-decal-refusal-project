import unittest
try:
    import torch
except ImportError:
    torch=None
from stat198.extract_directions import assess


@unittest.skipIf(torch is None,'Torch mathematics checked on the GPU host before model loading')
class DirectionMathTests(unittest.TestCase):
    def test_unequal_class_means_and_zero_embedding_coordinates(self):
        def tensor(values):
            x=torch.zeros((len(values),5,18,3),dtype=torch.float32)
            for i,value in enumerate(values):x[i,:,1:,0]=value
            return x
        cache={'harmful_train':tensor([3,4,5]),'harmless_train':tensor([0,2]),
               'harmful_val':tensor([3,5]),'harmless_val':tensor([0,2])}
        difference,unit,means,projections,summary=assess(cache,[-5,-4,-3,-2,-1])
        self.assertEqual(difference[3,10,0].item(),3)
        self.assertTrue(torch.equal(difference[:,0],torch.zeros((5,3),dtype=torch.float64)))
        self.assertEqual(summary['candidate_count'],90)
        self.assertEqual(summary['nonzero_candidate_count'],85)
        self.assertEqual(summary['primary']['validation_auc'],1)
        self.assertEqual(summary['primary']['validation_balanced_accuracy'],1)
        self.assertTrue(torch.isfinite(unit).all())
