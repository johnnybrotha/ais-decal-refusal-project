"""Package extraction inputs locally, without starting GPU compute."""
import json
from pathlib import Path
import sys
import tarfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from stat198.extract_directions import load_kept, PRIMARY_LAYER, PRIMARY_POSITION, RANDOM_CONTROL_COUNT, RANDOM_CONTROL_SEED
from stat198.check_refusals import MODEL,REVISION,SPLITS,sha256


def prepare():
    experiment=ROOT/'artifacts/experiments/002-extract-directions'
    if (experiment/'plan.json').exists() and json.loads((experiment/'plan.json').read_text())['status']!='prepared_not_run':
        raise FileExistsError('Preserve the completed run plan')
    data=ROOT/'artifacts/datasets/seed-198-v1'
    baseline=ROOT/'artifacts/experiments/001-check-refusal-tendency/private/run-001/checked-prompts'
    _,inputs=load_kept(data,baseline)
    files={ROOT/'src/stat198'/n:Path('src/stat198')/n for n in ('__init__.py','data.py','smoke.py','check_refusals.py','extract_directions.py')}
    files[ROOT/'tests/test_direction_math_torch.py']=Path('tests/test_direction_math_torch.py')
    for n in ('manifest.json','split-ids.json'):files[data/n]=Path('data')/n
    for split in SPLITS:files[data/'private'/f'{split}.json']=Path('data/private')/f'{split}.json'
    for n in ('metadata.json','summary.json','decisions.json','private/scores.jsonl'):files[baseline/n]=Path('baseline')/n
    private=experiment/'private';private.mkdir(parents=True,exist_ok=True)
    def portable(member):
        member.uid=member.gid=0;member.uname=member.gname='';return member
    with tarfile.open(private/'gpu-inputs.tar.gz','w:gz') as archive:
        for source,target in files.items():archive.add(source,arcname=str(target),recursive=False,filter=portable)
    members=[str(t) for t in files.values()]
    assert not any('_test.json' in n or '.env' in n or '.secrets' in n for n in members)
    upstream=json.loads((ROOT/'reference/pipeline/runs/gemma-2b-it/direction_metadata.json').read_text())
    assert upstream=={'pos':PRIMARY_POSITION,'layer':PRIMARY_LAYER}
    plan=dict(status='prepared_not_run',model=MODEL,revision=REVISION,dtype='bfloat16',input_verification=inputs,
        primary_coordinate_fixed_before_validation=dict(position=PRIMARY_POSITION,layer_index=PRIMARY_LAYER,
          reference='andyrdt/refusal_direction at 9d852fae1a9121c78b29142de733cb1340770cc3: pipeline/runs/gemma-2b-it/direction_metadata.json'),
        methods=['Cache decoder block inputs separately for all five suffix positions and 18 blocks.',
                 'Compute harmful minus harmless extraction means in FP64; each class uses its own count.',
                 'Report all 90 candidate slots, explicitly marking zero differences at fixed input embeddings.',
                 'Evaluate validation projection ROC AUC and accuracy using extraction-midpoint thresholds.',
                 'Use authors coordinate for primary comparison; do not choose a winner from validation.',
                 'Report fixed random-direction controls descriptively, without a p-value claim.'],
        random_controls=dict(count=RANDOM_CONTROL_COUNT,seed=RANDOM_CONTROL_SEED),
        budget=dict(maximum_spend_usd=1,maximum_hourly_compute_usd=.30,stop_deadline_minutes=20),
        bundle_members=members,file_sha256={str(target):sha256(source) for source,target in files.items()},
        boundaries=['No held-out test prompts in bundle.','No text generated.','No activation changes.','No steering or ablation.'],
        gpu_used=False)
    (experiment/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    print('Prepared 307 kept prompts for unchanged-model recording; held-out prompt files excluded.')


if __name__=='__main__':prepare()
