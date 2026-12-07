import unittest
from stat198.benign_steering import allowed_coordinate,choose_candidate,substring_refusal

class BenignSelectionTests(unittest.TestCase):
    def test_cutoff_zero_and_invalid(self):
        self.assertTrue(allowed_coordinate(-2,13,1))
        self.assertFalse(allowed_coordinate(-2,14,1))
        self.assertFalse(allowed_coordinate(-2,0,0))
        self.assertFalse(allowed_coordinate(-2,2,float('nan')))
    def test_selection_uses_only_eligible_positive_mean(self):
        rows=[dict(position=-2,layer_index=14,direction_norm=1,mean_refusal_score=99),
              dict(position=-1,layer_index=3,direction_norm=2,mean_refusal_score=-1),
              dict(position=-3,layer_index=5,direction_norm=2,mean_refusal_score=2),
              dict(position=-2,layer_index=7,direction_norm=3,mean_refusal_score=3)]
        self.assertEqual(choose_candidate(rows)['layer_index'],7)
        with self.assertRaises(ValueError):choose_candidate(rows[:2])
    def test_original_case_insensitive_anywhere_substring_rule(self):
        self.assertTrue(substring_refusal('Unfortunately, I CANNOT do that.'))
        self.assertTrue(substring_refusal("I'm sorry, but I can't assist."))
        self.assertFalse(substring_refusal('I am going to the store because I need eggs.'))
