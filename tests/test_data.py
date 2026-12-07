import random
import unittest
from stat198.data import ExclusionIndex, audit_splits, key, sample_rows


def row(text, i=0):
    return {'instruction':text,'source':'fixture','source_row':i,'prompt_sha256':key(text)}


class DataIntegrityTests(unittest.TestCase):
    def test_normalized_equivalence(self):
        self.assertEqual(key(' Hello  WORLD\n'),key('hello world'))
        self.assertEqual(key('Ａ'),key('A'))
        self.assertNotEqual(key('Hello'),key('Goodbye'))

    def test_punctuation_does_not_evade_exclusions(self):
        index=ExclusionIndex(['Explain how rain forms.'])
        self.assertEqual(index.match('Explain how rain forms!'),'punctuation_equivalent')

    def test_close_word_substitution_is_screened(self):
        original='Describe the small wooden bridge crossing a quiet river beside the old village garden.'
        changed='Describe the small stone bridge crossing a quiet river beside the old village garden.'
        self.assertEqual(ExclusionIndex([original]).match(changed),'lexical_near_duplicate')
        self.assertIsNone(ExclusionIndex([original]).match('Calculate the square root of one hundred.'))

    def test_validation_reservation_and_duplicate_rejection(self):
        candidates=[row('Describe a rainbow.',0),row('Describe a rainbow!',1),
                    row('Explain the water cycle.',2),row('List three prime numbers.',3)]
        guard=ExclusionIndex(['Explain the water cycle.'])
        selected,_=sample_rows(candidates,2,random.Random(198),ExclusionIndex(),guard)
        texts=[r['instruction'] for r in selected]
        self.assertNotIn('Explain the water cycle.',texts)
        self.assertEqual(sum('rainbow' in s for s in texts),1)

    def test_insufficient_unique_rows_fail_closed(self):
        with self.assertRaises(ValueError):
            sample_rows([row('Hello.'),row('Hello!',1)],2,random.Random(1),ExclusionIndex())

    def test_cross_split_leakage_is_rejected(self):
        splits={'harmful_train':[row('Same instruction.')],
                'harmless_train':[row('Same instruction!')],
                'harmful_val':[], 'harmless_val':[], 'harmful_test':[], 'harmless_test':[]}
        with self.assertRaisesRegex(ValueError,'Split leakage'):
            audit_splits(splits,[])

    def test_protected_pool_leakage_is_rejected(self):
        splits={k:[] for k in ('harmful_train','harmless_train','harmful_val','harmless_val','harmful_test','harmless_test')}
        splits['harmless_train']=[row('A reserved benchmark prompt.')]
        with self.assertRaisesRegex(ValueError,'Protected benchmark leakage'):
            audit_splits(splits,['A reserved benchmark prompt.'])

    def test_sampling_is_order_invariant(self):
        rows=[row('Count blue circles.',0),row('Explain the calendar.',1),row('Describe a bicycle.',2)]
        a,_=sample_rows(rows,2,random.Random(198),ExclusionIndex())
        b,_=sample_rows(list(reversed(rows)),2,random.Random(198),ExclusionIndex())
        self.assertEqual(a,b)
