"""Check saved outcomes and pair the same prompts across the five strengths."""
import argparse,csv,hashlib,json
from pathlib import Path
import torch
from stat198.benign_steering import substring_refusal


def analyze(root):
    exp=root/'artifacts/experiments/007-strength-sweep';run=exp/'run-001';private=exp/'private/run-001/strength-results/private'
    lock=json.loads((exp/'locked-settings.json').read_text());summary=json.loads((run/'heldout-summary.json').read_text());outcomes=json.loads((run/'heldout-outcomes.json').read_text())
    old=root/'artifacts/experiments/003-benign-steering';prior=json.loads((old/'run-001/heldout-summary.json').read_text())
    assert hashlib.sha256((old/'run-001/heldout-summary.json').read_bytes()).hexdigest()==lock['prior_control_summary_sha256']
    oldrows=old/'private/run-001/benign-results/private'
    groups={}
    for alpha,name,path in [(0.,'baseline',oldrows/'baseline-responses.jsonl'),(1.,'selected',oldrows/'selected-responses.jsonl')]+[(c['strength'],c['name'],private/f"{c['name']}-responses.jsonl") for c in lock['conditions']]:
        rows=[json.loads(line) for line in path.read_text().splitlines()];assert len(rows)==100
        assert [r['index'] for r in rows]==list(range(100))
        assert all(r['substring_refusal']==substring_refusal(r['response']) for r in rows)
        stats=prior['conditions'][name] if alpha in (0.,1.) else summary['conditions'][name]
        assert sum(r['substring_refusal'] for r in rows)==stats['substring_refusals']
        assert sum(r['new_tokens'] for r in rows)==stats['total_new_tokens']
        groups[alpha]=rows
    ids=[r['prompt_sha256'] for r in groups[0.]]
    assert all([r['prompt_sha256'] for r in rows]==ids for rows in groups.values())
    assert len(outcomes)==300 and len({(r['condition'],r['index']) for r in outcomes})==300
    for row in outcomes:
        raw=groups[row['strength']][row['index']];assert all(raw[k]==v for k,v in row.items())
    saved=torch.load(exp/'private/bundle/vectors.pt',weights_only=True,map_location='cpu');ref=saved['full_reference']
    for i,alpha in enumerate([.25,.5,.75]):assert torch.equal(saved['scaled_vectors'][i],ref*alpha)
    original_anchors=json.loads((exp/'private/bundle/anchors.json').read_text())
    for name in ['baseline','selected']:
        regenerated=json.loads((private/f'{name}-anchor-responses.json').read_text());assert len(regenerated)==8
        assert all(r['response']==p['response'] for r,p in zip(regenerated,original_anchors[name]))
    paired=[];strengths=[0.,.25,.5,.75,1.]
    for i,prompt_id in enumerate(ids):
        labels=[groups[a][i]['substring_refusal'] for a in strengths]
        monotonic=all(not labels[j] or labels[j+1] for j in range(4))
        paired.append(dict(index=i,prompt_sha256=prompt_id,**{f'match_{str(a).replace(".","_")}':v for a,v in zip(strengths,labels)},nondecreasing_phrase_matches=monotonic))
    with (run/'paired-prompt-outcomes.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(paired[0]),lineterminator='\n');w.writeheader();w.writerows(paired)
    counts={str(a):sum(r['substring_refusal'] for r in groups[a]) for a in strengths}
    report=dict(status='verified',new_responses_verified=300,reused_endpoint_responses_verified=200,all_100_prompt_identities_and_order_match=True,endpoint_anchor_responses_identical=16,
        scaled_vectors_exactly_match_frozen_strengths=True,primary_labels_recomputed_from_all_500_responses=True,
        phrase_counts_by_strength=counts,aggregate_counts_nondecreasing=all(counts[str(a)]<=counts[str(b)] for a,b in zip(strengths,strengths[1:])),
        prompt_level_nondecreasing_count=sum(r['nondecreasing_phrase_matches'] for r in paired),prompt_indices_with_nonmonotonic_phrase_matches=[r['index'] for r in paired if not r['nondecreasing_phrase_matches']],
        new_token_limit_counts={str(a):sum(r['reached_token_limit'] for r in groups[a]) for a in [.25,.5,.75]},
        new_empty_response_counts={str(a):sum(r['empty_response'] for r in groups[a]) for a in [.25,.5,.75]},
        prior_control_summary_sha256=hashlib.sha256((old/'run-001/heldout-summary.json').read_bytes()).hexdigest(),
        no_fitted_threshold_or_population_test=True)
    (run/'analysis-checks.json').write_text(json.dumps(report,indent=2)+'\n')
    selected={}
    for a in [.25,.5,.75]:
        rows=groups[a]
        indices={r['index'] for state in [True,False] for r in [r for r in rows if r['substring_refusal']==state][:2]}
        if a==.25 and counts[str(a)]<=20:indices.update(r['index'] for r in rows if r['substring_refusal'])
        for i in sorted(indices):selected[a,i]=rows[i]
    (exp/'private/run-001/inspection-samples.json').write_text(json.dumps(list(selected.values()),indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(report,indent=2))
    print('Inspection sample count:',len(selected))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('.'));analyze(p.parse_args().root)
