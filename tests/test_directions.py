import math
import unittest
from stat198.extract_directions import auc


class ValidationMetricTests(unittest.TestCase):
    def test_perfect_separation_and_wrong_orientation(self):
        self.assertEqual(auc([3,4],[1,2]),1)
        self.assertEqual(auc([1,2],[3,4]),0)

    def test_ties_count_as_half(self):
        self.assertEqual(auc([1,1],[1,1]),.5)
        self.assertEqual(auc([1,2],[1,2]),.5)

    def test_known_pairwise_result(self):
        # 3 wins out of 4 harmful-benign pairs.
        self.assertEqual(auc([2,4],[1,3]),.75)

    def test_invalid_or_empty_groups_fail(self):
        with self.assertRaises(ValueError):auc([], [1])
        with self.assertRaises(ValueError):auc([math.nan], [1])
