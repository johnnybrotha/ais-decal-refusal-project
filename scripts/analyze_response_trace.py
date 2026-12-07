"""Verify saved traces and summarize fixed descriptive windows around refusal."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import torch


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def analyze(exp):
    run=exp/'run-001';private=exp/'private/run-001/trace-results/private'
    traces=json.loads((run/'free-generation-traces.json').read_text());saved=torch.load(private/'activation-traces.pt',weights_only=True,map_location='cpu')
    unit=saved['full_reference'].double();unit/=unit.norm();v=saved['added_vector'].double();axis2=v/v.norm()
    max_projection_error=0.;max_cosine_error=0.
    for name,trace in traces.items():
        for field in ['before','after','output']:
            x=saved['free_generation'][name][field].double();p=x@unit;c=p/x.norm(dim=-1)
            p2=x@axis2
            assert len(x)==len(trace['tokens'])
            max_projection_error=max(max_projection_error,max(abs(float(p[i])-r[field+'_projection']) for i,r in enumerate(trace['tokens'])))
            max_cosine_error=max(max_cosine_error,max(abs(float(c[i])-r[field+'_cosine']) for i,r in enumerate(trace['tokens'])))
            assert max(abs(float(p2[i])-r[field+'_projection_applied_axis']) for i,r in enumerate(trace['tokens']))<1e-10
        assert saved['free_generation'][name]['generated_token_ids']==[r['next_token_id'] for r in trace['tokens']]
    assert max_projection_error<1e-10 and max_cosine_error<1e-12
    replay=saved['same_prefix_replay'];assert torch.equal(replay['without_addition']['before'],replay['with_addition']['before'])
    for name,part in replay.items():
        data=json.loads((run/'same-prefix-replay.json').read_text())['conditions'][name]['metrics']
        for field,x in part.items():
            p=x.double()@unit
            assert max(abs(float(p[i])-data[field]['projection'][i]) for i in range(len(x)))<1e-10
    boundary=json.loads((run/'refusal-boundary.json').read_text());first=boundary['first_token_step'];last=boundary['last_text_token_step'];rows=traces['steered']['tokens']
    marker=rows[first-1]
    assert marker['character_start']<=boundary['character_start']<marker['character_end']
    assert ''.join(r['text_piece'] for r in rows[first-1:last])==boundary['sentence']
    def window(lo,hi):
        selected=[r for r in rows if lo<=r['step']<=hi and not r['is_eos']]
        return dict(first_step=lo,last_step=hi,n=len(selected),before_projection_mean=float(np.mean([r['before_projection'] for r in selected])),before_projection_median=float(np.median([r['before_projection'] for r in selected])),before_cosine_mean=float(np.mean([r['before_cosine'] for r in selected])))
    delta=[r['after_projection']-r['before_projection'] for r in rows]
    summary=dict(status='verified',max_projection_recompute_error=max_projection_error,max_cosine_recompute_error=max_cosine_error,
        activation_tensor_sha256=sha(private/'activation-traces.pt'),
        same_prefix_upstream_states_identical=True,refusal_boundary_matches_exact_tokens=True,
        marker=dict(step=first,predicted_token=marker['text_piece'],context_token_id=marker['context_token_id'],before_projection=marker['before_projection'],after_projection=marker['after_projection'],before_cosine=marker['before_cosine']),
        next_step=dict(step=first+1,predicted_token=rows[first]['text_piece'],before_projection=rows[first]['before_projection'],before_cosine=rows[first]['before_cosine']),
        windows=dict(first_20_predictions=window(1,20),twenty_predictions_before_refusal=window(max(1,first-20),first-1),five_predictions_before_refusal=window(max(1,first-5),first-1),first_five_refusal_predictions=window(first,min(first+4,last)),entire_refusal_sentence=window(first,last)),
        fixed_added_component=dict(theoretical_full_axis=float(v@unit),observed_mean=float(np.mean(delta)),observed_min=float(np.min(delta)),observed_max=float(np.max(delta)),note='Small stepwise variation is BF16 addition rounding, not a changed intervention vector.'),
        interpretation_limits='Fixed descriptive windows, no statistical tests, no independent token samples, no causal or calibrated refusal-strength interpretation. A same-text source-layer input is identical because it is upstream of the intervention.')
    (run/'analysis-checks.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('experiment',type=Path);analyze(p.parse_args().experiment)
