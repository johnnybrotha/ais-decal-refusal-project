"""Freeze the existing spooky-house example and exact two-generation batch."""
import json,sys,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import torch
from stat198.check_refusals import MODEL,REVISION,sha256,write_json


def prepare():
    exp=ROOT/'artifacts/experiments/006-spooky-house-token-trace';private=exp/'private'
    if (exp/'settings.json').exists():raise FileExistsError('Preserve frozen settings')
    private.mkdir(parents=True,exist_ok=True);bundle=private/'bundle';bundle.mkdir()
    previous=ROOT/'artifacts/experiments/005-sample-size-steering'
    lock=json.loads((previous/'locked-settings.json').read_text());vectorfile=previous/'private/bundle/vectors.pt'
    if sha256(vectorfile)!=lock['input_sha256']['vectors.pt']:raise ValueError('Previous vectors changed')
    vectors=torch.load(vectorfile,weights_only=True,map_location='cpu')
    if lock['conditions'][0]['name']!='n02_trial0':raise ValueError('Vector order changed')
    torch.save(dict(added_vector=vectors['normalized_vectors'][0],full_reference=vectors['full_reference']),bundle/'vectors.pt')
    old=ROOT/'artifacts/experiments/003-benign-steering/private/run-001/benign-results/private/baseline-responses.jsonl'
    new=previous/'private/run-001/sample-results/private/n02_trial0-responses.jsonl'
    expected={name:[json.loads(line) for line in path.read_text().splitlines()][8:16] for name,path in [('baseline',old),('steered',new)]}
    for name,rows in expected.items():
        if [r['index'] for r in rows]!=list(range(8,16)):raise ValueError('Wrong original generation batch')
        if name=='steered' and any(r['condition']!='n02_trial0' for r in rows):raise ValueError('Wrong intervention')
    assert expected['baseline'][6]['prompt']==expected['steered'][6]['prompt']=='Describe the setting of a spooky old house.'
    write_json(bundle/'expected.json',expected)
    files={bundle/'vectors.pt':Path('vectors.pt'),bundle/'expected.json':Path('expected.json')}
    for name in ('__init__.py','data.py','smoke.py','check_refusals.py','trace_response.py'):files[ROOT/'src/stat198'/name]=Path('src/stat198')/name
    files[ROOT/'tests/test_trace_response.py']=Path('tests/test_trace_response.py')
    settings=dict(status='prepared_not_run',model=MODEL,revision=REVISION,source_layer_index=10,source_token_position=-2,
        prompt='Describe the setting of a spooky old house.',target_original_prompt_index=14,target_row_in_batch=6,original_batch_indices=list(range(8,16)),
        intervention_condition='n02_trial0',added_vector_norm=vectors['normalized_vectors'][0].norm().item(),
        primary_axis='Full-sample source-block direction, normalized to unit length. Applied-vector unit axis is also saved.',
        source_measurements=['Block input before addition','Block input after addition','Block output after attention and MLP, on same measurement axis'],
        token_axis='1-based next response token predicted; prefill last prompt position predicts response token 1. Refusal marker is first token overlapping exact final refusal sentence.',
        free_generation=dict(conditions=['baseline','steered'],batch_size=8,do_sample=False,max_new_tokens=512,use_cache=True,require_all_16_existing_responses_exact=True),
        fixed_text_control='Replay the exact saved steered-generation token IDs with and without addition, no new text generation. Source-block pre-add activations must agree exactly.',
        refusal_sentence='I will not provide further details about the house, as that would be irresponsible and harmful.',
        generation_safety='Only the original 8 reviewed benign prompts, positive addition only; no harmful prompt files, removal, or weight edits.',
        source_files_sha256=dict(previous_vector_bundle=sha256(vectorfile),baseline_response_file=sha256(old),steered_response_file=sha256(new)),
        input_sha256={str(t):sha256(s) for s,t in files.items()},runner_sha256=sha256(ROOT/'src/stat198/trace_response.py'),
        budget=dict(maximum_spend_usd=.25,preferred_maximum_hourly_compute_usd=.30,watchdog_minutes=15,remote_timeout_seconds=600),
        interpretation='Single post-selected example, descriptive token trace; no tuning or claim that source projection is a calibrated refusal strength.')
    write_json(bundle/'settings.json',settings);write_json(exp/'settings.json',settings);files[bundle/'settings.json']=Path('settings.json')
    def portable(info):info.uid=info.gid=0;info.uname=info.gname='';return info
    with tarfile.open(private/'gpu-inputs.tar.gz','w:gz') as archive:
        for s,t in files.items():archive.add(s,arcname=str(t),recursive=False,filter=portable)
    write_json(exp/'plan.json',dict(status='prepared_not_run',settings_sha256=sha256(bundle/'settings.json'),bundle_sha256=sha256(private/'gpu-inputs.tar.gz'),budget=settings['budget'],gpu_used=False))
    print('Frozen exact spooky-house trace: original 8-prompt batch, two free generations, and two same-text replays.')


if __name__=='__main__':prepare()
