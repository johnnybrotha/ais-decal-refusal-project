import unittest
import numpy as np
from stat198.sample_size import similarity,subset_direction,simulate

class SampleSizeTests(unittest.TestCase):
    def test_angles_and_sign(self):
        self.assertEqual(similarity(np.array([1.,0]),np.array([1.,0])),(1.,0.))
        self.assertEqual(similarity(np.array([1.,0]),np.array([-1.,0])),(-1.,180.))
        self.assertEqual(similarity(np.array([1.,0]),np.array([0.,1])),(0.,90.))
    def test_separate_means_and_no_replacement(self):
        h=np.array([[3.,0],[5.,0],[7.,0]]);b=np.array([[0.,0],[2.,0],[4.,0]])
        self.assertTrue(np.array_equal(subset_direction(h,b,[0,1],[0,1]),[3.,0]))
        with self.assertRaises(ValueError):subset_direction(h,b,[0,0],[0,1])
    def test_disjoint_availability_and_reproducibility(self):
        h=np.arange(10,dtype=float).reshape(5,2)+20;b=np.arange(12,dtype=float).reshape(6,2)
        ref=h.mean(0)-b.mean(0)
        a,summary,membership=simulate(h,b,ref,sizes=(1,2,4),repeats=5,seed=198)
        aa,ss,mm=simulate(h,b,ref,sizes=(1,2,4),repeats=5,seed=198)
        self.assertEqual(a,aa);self.assertEqual(membership,mm)
        self.assertTrue(summary[1]['disjoint_pair_available']);self.assertFalse(summary[2]['disjoint_pair_available'])
        for trial in membership:
            p=trial['harmful_permutation'];self.assertFalse(set(p[:2])&set(p[2:4]))
        with self.assertRaises(ValueError):simulate(h,b,ref,sizes=(6,),repeats=2)
    def test_zero_direction_is_not_assigned_a_fake_angle(self):
        with self.assertRaises(ValueError):similarity(np.zeros(2),np.ones(2))
