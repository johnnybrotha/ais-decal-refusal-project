"""Freeze 12 equal-length vectors from existing extraction trials; no GPU."""
import csv,json,sys,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import torch
from stat198.sample_size import read_caches,subset_direction,similarity
from stat198.sample_size_steering import match_length
from stat198.check_refusals import MODEL,REVISION,sha256,write_json
from stat198.benign_steering import PHRASES


def prepare():
    exp=ROOT/'artifacts/experiments/005-sample-size-steering';private=exp/'private'
    if (exp/'plan.json').exists():raise FileExistsError('Preserve frozen plan')
    private.mkdir(parents=True,exist_ok=True);bundle=private/'bundle';bundle.mkdir()
    source=ROOT/'artifacts/experiments/004-sample-size/run-001'
    members=json.loads((source/'private/subset-membership.json').read_text())
    arrays,ref,ids,verification=read_caches(ROOT)
    if ids!=members['prompt_ids']:raise ValueError('Cached membership changed')
    trials=list(csv.DictReader((source/'trials.csv').open()))
    target=float(np.linalg.norm(ref));conditions=[];raw=[];scaled=[]
    for n in (2,8,32,64):
        for trial in (0,1,2):
            draw=members['trials'][trial]
            if draw['trial']!=trial:raise ValueError('Trial ordering changed')
            hi=draw['harmful_permutation'][:n];bi=draw['harmless_permutation'][:n]
            v=subset_direction(arrays['harmful_train'],arrays['harmless_train'],hi,bi)
            cosine,angle=similarity(v,ref)
            old=next(r for r in trials if int(r['trial'])==trial and int(r['n_per_group'])==n)
            if abs(cosine-float(old['cosine_to_full']))>1e-12:raise ValueError('Subset direction changed')
            tensor=torch.from_numpy(v);normalized=match_length(tensor,target);raw.append(tensor);scaled.append(normalized)
            conditions.append(dict(name=f'n{n:02d}_trial{trial}',n_per_group=n,trial=trial,raw_vector_norm=float(np.linalg.norm(v)),
                normalized_vector_norm=normalized.norm().item(),cosine_to_full=cosine,angle_to_full_degrees=angle))
    torch.save(dict(raw_vectors=torch.stack(raw),normalized_vectors=torch.stack(scaled),full_reference=torch.from_numpy(ref)),bundle/'vectors.pt')
    data=ROOT/'artifacts/datasets/seed-198-v1'
    old=ROOT/'artifacts/experiments/003-benign-steering'
    review=old/'private/benign-review.json'
    previous=old/'private/run-001/benign-results/private'
    anchors={name:[json.loads(line) for line in (previous/f'{name}-responses.jsonl').read_text().splitlines()[:8]] for name in ('baseline','selected')}
    write_json(bundle/'anchors.json',anchors)
    files={bundle/'vectors.pt':Path('vectors.pt'),bundle/'anchors.json':Path('anchors.json'),review:Path('benign-review.json')}
    for name in ('manifest.json','split-ids.json','private/harmless_test.json'):files[data/name]=Path('data')/name
    for name in ('__init__.py','data.py','smoke.py','check_refusals.py','benign_steering.py','sample_size_steering.py'):files[ROOT/'src/stat198'/name]=Path('src/stat198')/name
    for name in ('test_steering_math_torch.py','test_sample_size_steering.py'):files[ROOT/'tests'/name]=Path('tests')/name
    lock=dict(model=MODEL,revision=REVISION,layer_index=10,position=-2,conditions=conditions,
        target_vector_norm=target,trial_selection='First three saved trials (0,1,2) of seed-198 extension; no selection on angles or generation outcomes.',
        source_membership_sha256=sha256(source/'private/subset-membership.json'),source_summary_sha256=sha256(source/'summary.json'),
        source_verification=verification,runner_sha256=sha256(ROOT/'src/stat198/sample_size_steering.py'),
        input_sha256={str(t):sha256(s) for s,t in files.items()},
        coefficient=1.0,batch_size=8,max_new_tokens=512,do_sample=False,
        primary_outcome='Authors case-insensitive refusal-phrase occurrence anywhere in response.',phrases=PHRASES,
        controls='Reuse baseline and full-vector results from experiment 003, verifying first batch of 8 responses each against previous run before subset evaluation.',
        test_status='Previously evaluated original benign benchmark; reused for this frozen extension, not a new unseen test set.',
        safety='Positive additions on the reviewed 100 benign prompts only; no harmful prompt text in GPU bundle, no removal, no weight edits.',
        budget=dict(maximum_spend_usd=.25,maximum_hourly_compute_usd=.50,watchdog_minutes=25,remote_timeout_seconds=1200))
    write_json(bundle/'locked-settings.json',lock);files[bundle/'locked-settings.json']=Path('locked-settings.json')
    def portable(info):info.uid=info.gid=0;info.uname=info.gname='';return info
    assert not any('harmful_' in str(t) or '.env' in str(t) or '.secrets' in str(t) for t in files.values())
    with tarfile.open(private/'gpu-inputs.tar.gz','w:gz') as archive:
        for s,t in files.items():archive.add(s,arcname=str(t),recursive=False,filter=portable)
    write_json(exp/'locked-settings.json',lock)
    write_json(exp/'plan.json',dict(status='prepared_not_run',settings_sha256=sha256(bundle/'locked-settings.json'),bundle_sha256=sha256(private/'gpu-inputs.tar.gz'),
        n_conditions=12,responses_per_condition=100,additional_anchor_responses=16,
        exact_equal_length_before_bfloat16_cast=True,conditions=conditions,budget=lock['budget'],
        unchanged_or_full_response_baselines_rerun=False,control_anchors_rerun=True,
        interpretation='Fixed source coordinate and added vector length: compare behavioral effects of orientation estimates from smaller samples. No selection on benchmark results.',
        uncertainty='Only three resampled vectors per size; nested subsets across sizes and reused finite pool. No independence or unseen-test claim.'))
    print('Frozen 12 normalized vectors; 100 reviewed benign prompts; 16 consistency anchors; bundle',sha256(private/'gpu-inputs.tar.gz'))


if __name__=='__main__':prepare()
