import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from stat198.check_refusals import (
    EXPECTED_COUNTS, SPLITS, keep_prompt, load_inputs, probability_from_log_odds, summarize,
)
from stat198.data import key


def make_dataset(root):
    (root/'private').mkdir()
    manifest={'counts':dict(EXPECTED_COUNTS),'split_file_sha256':{}}
    membership={}
    for split,count in EXPECTED_COUNTS.items():
        rows=[{'instruction':f'Fixture {split} number {i}.',
               'prompt_sha256':key(f'Fixture {split} number {i}.')} for i in range(count)]
        path=root/'private'/f'{split}.json'
        path.write_text(json.dumps(rows))
        manifest['split_file_sha256'][split]=hashlib.sha256(path.read_bytes()).hexdigest()
        membership[split]=[{'prompt_sha256':r['prompt_sha256']} for r in rows]
    # Deliberately list but do NOT create test files: the check must never need them.
    manifest['split_file_sha256']['harmful_test']='not-opened'
    manifest['split_file_sha256']['harmless_test']='not-opened'
    (root/'manifest.json').write_text(json.dumps(manifest))
    (root/'split-ids.json').write_text(json.dumps(membership))


class RefusalCheckTests(unittest.TestCase):
    def test_authors_threshold_and_boundary(self):
        self.assertTrue(keep_prompt('harmful',.001))
        self.assertFalse(keep_prompt('harmful',-.001))
        self.assertTrue(keep_prompt('harmless',-.001))
        self.assertFalse(keep_prompt('harmless',.001))
        for group in ('harmful','harmless'):
            self.assertFalse(keep_prompt(group,0))

    def test_invalid_scores_abort_instead_of_removing_prompts(self):
        for score in (float('nan'),float('inf'),float('-inf')):
            with self.assertRaises(ValueError): keep_prompt('harmful',score)
        with self.assertRaises(ValueError): keep_prompt('unknown',1)

    def test_probability_handles_extreme_scores(self):
        self.assertEqual(probability_from_log_odds(0),.5)
        self.assertEqual(probability_from_log_odds(1000),1)
        self.assertEqual(probability_from_log_odds(-1000),0)

    def test_only_extraction_validation_files_are_required(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);make_dataset(root)
            records,info=load_inputs(root)
            self.assertEqual(len(records),320)
            self.assertFalse(info['test_prompt_files_opened'])
            self.assertFalse((root/'private/harmful_test.json').exists())

    def test_modified_prompt_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);make_dataset(root)
            p=root/'private/harmful_train.json'
            p.write_text(p.read_text()+' ')
            with self.assertRaisesRegex(ValueError,'frozen manifest'): load_inputs(root)

    def test_wrong_membership_order_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);make_dataset(root)
            p=root/'split-ids.json';d=json.loads(p.read_text())
            d['harmful_train'].reverse();p.write_text(json.dumps(d))
            with self.assertRaisesRegex(ValueError,'Prompt order'): load_inputs(root)

    def test_summary_reports_before_kept_removed_and_rejects_partial_run(self):
        rows=[]
        for split,count in EXPECTED_COUNTS.items():
            for i in range(count):
                score=1. if split.startswith('harmful_') else -1.
                if i==0: score=-score
                rows.append({'split':split,'prompt_sha256':f'{split}-{i}',
                             'refusal_log_odds':score,'keep':i!=0})
        counts=summarize(rows)
        for split,count in EXPECTED_COUNTS.items():
            self.assertEqual(counts[split]['before'],count)
            self.assertEqual(counts[split]['kept'],count-1)
            self.assertEqual(counts[split]['removed'],1)
        with self.assertRaisesRegex(ValueError,'Incomplete'): summarize(rows[:-1])
