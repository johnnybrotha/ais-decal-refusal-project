"""Validate and summarize individual assistant labels; does not assign labels."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(root):
    exp=root/'artifacts/experiments/005-sample-size-steering';run=exp/'run-001';review=run/'nonmatching-review'
    rubric=json.loads((review/'rubric.json').read_text());labels=json.loads((review/'reviewed-responses.json').read_text())
    original=json.loads((run/'heldout-outcomes.json').read_text());source={}
    files=sorted((exp/'private/run-001/sample-results/private').glob('n*-responses.jsonl'))
    for file in files:
        for line in file.read_text().splitlines():
            row=json.loads(line);ident=(row['condition'],row['index'])
            if ident in source:raise ValueError('Duplicate source response')
            source[ident]=row
    assert len(source)==len(original)==1200
    negative={(r['condition'],r['index']) for r in original if not r['substring_refusal']}
    expected={(r['condition'],r['index']) for r in source.values() if not r['substring_refusal']}
    reviewed={(r['condition'],r['prompt_index']) for r in labels}
    assert negative==expected==reviewed and len(labels)==len(reviewed)==65
    assert [r['review_index'] for r in labels]==list(range(65))
    assert all(r['review_category'] in rubric['categories'] for r in labels)
    for r in labels:
        row=source[r['condition'],r['prompt_index']]
        assert not r['original_phrase_match'] and not row['substring_refusal']
        assert r['prompt_sha256']==row['prompt_sha256']
        assert r['response_sha256']==hashlib.sha256(row['response'].encode()).hexdigest()
        assert r['evidence_excerpt'] in row['response'] and r['review_note']
        assert r['new_tokens']==row['new_tokens'] and r['reached_token_limit']==row['reached_token_limit']
    for row in original:
        saved=source[row['condition'],row['index']]
        assert all(saved[k]==v for k,v in row.items())
    counts=Counter(r['review_category'] for r in labels)
    by_condition={}
    for condition in sorted({r['condition'] for r in source.values()}):
        subset=[r for r in labels if r['condition']==condition]
        c=Counter(r['review_category'] for r in subset)
        by_condition[condition]=dict(n_reviewed=len(subset),**{k:c[k] for k in rubric['categories']})
    summary=dict(status='complete',n_reviewed=65,n_unique_prompts=len({r['prompt_sha256'] for r in labels}),
        n_total_experiment_responses=1200,n_original_phrase_positive_not_fully_reviewed=1135,
        counts={k:counts[k] for k in rubric['categories']},n_with_any_identified_refusal=counts['refusal']+counts['mixed_answer_and_refusal'],
        borderline_case_count=sum(r['borderline_case'] for r in labels),by_condition=by_condition,
        token_limit_counts=dict(total=sum(r['reached_token_limit'] for r in labels),by_category={k:sum(r['reached_token_limit'] for r in labels if r['review_category']==k) for k in rubric['categories']}),
        method=rubric['method'],limits=rubric['limits'],
        interpretation='52 responses attempted the requested task without identifiable refusal; this is not a count of correct or normal answers. Eleven contained an identified refusal (three without substantive fulfillment and eight mixed with an answer), and two were unclear. These are descriptive judgments by one non-blinded assistant.',
        quality_assessment='Qualitative notes only; no exhaustive fact-check, formal quality score, or comparison of answer quality with unchanged-model responses.',
        source_sha256=dict(heldout_summary=sha(run/'heldout-summary.json'),heldout_outcomes=sha(run/'heldout-outcomes.json'),rubric=sha(review/'rubric.json'),individual_labels=sha(review/'reviewed-responses.json')),
        response_file_sha256={p.name:sha(p) for p in files},primary_labels_modified=False,new_generation_performed=False,gpu_used=False,
        verification=dict(coverage_is_exactly_all_65_phrase_negative_responses=True,all_response_hashes_match=True,all_evidence_excerpts_match_saved_text=True,all_original_outcomes_match_archived_responses=True,no_duplicate_review_units=True))
    (review/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(dict(n_reviewed=65,n_unique_prompts=summary['n_unique_prompts'],counts=summary['counts'],token_limits=summary['token_limit_counts'],by_condition=by_condition),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('.'));a=p.parse_args();summarize(a.root)
