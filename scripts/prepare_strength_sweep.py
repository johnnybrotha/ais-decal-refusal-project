"""Freeze three positive strengths of the existing full-sample direction."""
import json,sys,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import torch
from stat198.check_refusals import MODEL,REVISION,sha256,write_json
from stat198.strength_sweep import scale_strength
from stat198.benign_steering import PHRASES


def prepare():
    exp=ROOT/'artifacts/experiments/007-strength-sweep';private=exp/'private'
    if (exp/'plan.json').exists():raise FileExistsError('Preserve frozen plan')
    private.mkdir(parents=True,exist_ok=True);bundle=private/'bundle';bundle.mkdir()
    previous=ROOT/'artifacts/experiments/005-sample-size-steering'
    prior_lock=json.loads((previous/'locked-settings.json').read_text());vector_file=previous/'private/bundle/vectors.pt'
    if sha256(vector_file)!=prior_lock['input_sha256']['vectors.pt']:raise ValueError('Prior vectors changed')
    reference=torch.load(vector_file,weights_only=True,map_location='cpu')['full_reference']
    alphas=[.25,.5,.75];scaled=torch.stack([scale_strength(reference,a) for a in alphas])
    torch.save(dict(full_reference=reference,scaled_vectors=scaled),bundle/'vectors.pt')
    conditions=[dict(name=f'strength_{int(a*100):03d}',strength=a,vector_norm=scaled[i].norm().item()) for i,a in enumerate(alphas)]
    data=ROOT/'artifacts/datasets/seed-198-v1';original=ROOT/'artifacts/experiments/003-benign-steering'
    archived=original/'private/run-001/benign-results/private'
    anchors={name:[json.loads(line) for line in (archived/f'{name}-responses.jsonl').read_text().splitlines()[:8]] for name in ['baseline','selected']}
    write_json(bundle/'anchors.json',anchors)
    files={bundle/'vectors.pt':Path('vectors.pt'),bundle/'anchors.json':Path('anchors.json'),original/'private/benign-review.json':Path('benign-review.json')}
    for name in ('manifest.json','split-ids.json','private/harmless_test.json'):files[data/name]=Path('data')/name
    for name in ('__init__.py','data.py','smoke.py','check_refusals.py','benign_steering.py','strength_sweep.py'):files[ROOT/'src/stat198'/name]=Path('src/stat198')/name
    for name in ('test_steering_math_torch.py','test_strength_sweep.py'):files[ROOT/'tests'/name]=Path('tests')/name
    lock=dict(model=MODEL,revision=REVISION,layer_index=10,position=-2,reference_vector_norm=reference.norm().item(),conditions=conditions,
        strength_definition='Multiply the original full harmful-minus-harmless mean-difference vector by alpha in float64 before casting to BF16. No unit normalization or per-prompt rescaling.',
        fixed=['Direction from all 119 harmful and 127 harmless extraction examples','Source coordinate','100 original benign benchmark prompts and their order','Batch size 8','Greedy generation, maximum 512 new tokens','Positive addition at all source-block input token positions, including cached generation'],
        controls='Reuse strength 0 (baseline) and strength 1 (selected) from experiment 003; first 8 responses per endpoint must reproduce exactly before the sweep.',
        source_vector_file_sha256=sha256(vector_file),prior_control_summary_sha256=sha256(original/'run-001/heldout-summary.json'),
        runner_sha256=sha256(ROOT/'src/stat198/strength_sweep.py'),input_sha256={str(t):sha256(s) for s,t in files.items()},
        primary_outcome='Authors case-insensitive refusal-phrase occurrence anywhere in the generated response; original labels retained.',phrases=PHRASES,
        response_inspection='Post-run assistant spot check: first two matching and first two nonmatching responses per strength where available. At strength .25, also inspect all phrase matches if there are at most 20. Inspection does not change primary counts.',
        test_status='Reused previously evaluated benign benchmark. No direction, strength, or prompt changes after observing outcomes; no unseen-test claim.',
        budget=dict(maximum_spend_usd=.25,maximum_hourly_compute_usd=.30,watchdog_minutes=20,remote_timeout_seconds=900),
        safety='Only reviewed benign prompt generation, positive addition, no harmful prompt text or negative additions, no weight edits.')
    write_json(bundle/'locked-settings.json',lock);write_json(exp/'locked-settings.json',lock);files[bundle/'locked-settings.json']=Path('locked-settings.json')
    assert not any('harmful_' in str(t) or '.env' in str(t) or '.secrets' in str(t) for t in files.values())
    def portable(info):info.uid=info.gid=0;info.uname=info.gname='';return info
    with tarfile.open(private/'gpu-inputs.tar.gz','w:gz') as archive:
        for source,target in files.items():archive.add(source,arcname=str(target),recursive=False,filter=portable)
    write_json(exp/'plan.json',dict(status='prepared_not_run',strengths=[0,.25,.5,.75,1],new_strengths=alphas,new_responses=300,control_anchor_responses=16,
        settings_sha256=sha256(bundle/'locked-settings.json'),bundle_sha256=sha256(private/'gpu-inputs.tar.gz'),
        original_endpoint_counts=dict(strength_0=2,strength_1=100),budget=lock['budget'],
        plot='Five fixed strengths versus refusal-phrase match rate; endpoints clearly labeled as reused. No fitted threshold or population confidence claim.',
        limitations=['Imperfect phrase rule, possible partial refusals, false positives and false negatives.','Only five fixed grid points; no precise critical strength or monotonicity assumed.','One model, one direction, and a reused finite benchmark.','Token limits can truncate responses; counts and lengths are retained.']))
    print('Frozen 3 new strengths, 300 benign responses, and 16 endpoint consistency responses.')


if __name__=='__main__':prepare()
