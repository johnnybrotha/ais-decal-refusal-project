"""CPU-only direction stability from frozen activation caches; no model inference."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import tarfile
import time

import numpy as np

SIZES=(2,4,8,16,32,64)
REPEATS=200
SEED=198
POSITION=-2
LAYER=10


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def similarity(a,b):
    if not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('Non-finite vector')
    na=float(np.linalg.norm(a));nb=float(np.linalg.norm(b))
    if na==0 or nb==0:raise ValueError('Zero vector has no defined angle')
    cosine=float(np.clip(np.dot(a,b)/(na*nb),-1,1))
    return cosine,math.degrees(math.acos(cosine))


def subset_direction(h,b,hi,bi):
    if len(hi)!=len(bi) or len(hi)<1:raise ValueError('Use equal, positive sample counts per group')
    if len(set(map(int,hi)))!=len(hi) or len(set(map(int,bi)))!=len(bi):raise ValueError('Sampling must be without replacement')
    return h[hi].mean(axis=0,dtype=np.float64)-b[bi].mean(axis=0,dtype=np.float64)


def describe(values):
    values=np.asarray(values,dtype=np.float64)
    if not len(values) or not np.isfinite(values).all():raise ValueError('Invalid numeric summary')
    q=np.quantile(values,[.1,.25,.5,.75,.9])
    return dict(n=len(values),minimum=float(values.min()),p10=float(q[0]),p25=float(q[1]),
                median=float(q[2]),p75=float(q[3]),p90=float(q[4]),maximum=float(values.max()),mean=float(values.mean()))


def simulate(h,b,reference,sizes=SIZES,repeats=REPEATS,seed=SEED):
    if h.ndim!=2 or b.ndim!=2 or h.shape[1]!=b.shape[1] or reference.shape!=(h.shape[1],):raise ValueError('Unexpected activation shapes')
    if any(n<1 or n>min(len(h),len(b)) for n in sizes):raise ValueError('Requested subset exceeds saved group size')
    if not np.isfinite(h).all() or not np.isfinite(b).all():raise ValueError('Non-finite activation')
    rng=np.random.default_rng(seed);records=[];membership=[]
    ref_norm=float(np.linalg.norm(reference))
    for trial in range(repeats):
        hp=rng.permutation(len(h));bp=rng.permutation(len(b))
        membership.append(dict(trial=trial,harmful_permutation=hp.tolist(),harmless_permutation=bp.tolist()))
        # Prefixes make sizes nested within each trial. New permutations are drawn
        # between trials, without using validation or held-out outcomes.
        for n in sizes:
            direction=subset_direction(h,b,hp[:n],bp[:n])
            cosine,angle=similarity(direction,reference)
            record=dict(trial=trial,n_per_group=n,cosine_to_full=cosine,angle_to_full_degrees=angle,
                        norm_ratio_to_full=float(np.linalg.norm(direction))/ref_norm,
                        disjoint_pair_available=2*n<=min(len(h),len(b)),
                        cosine_between_disjoint=None,angle_between_disjoint_degrees=None)
            if record['disjoint_pair_available']:
                second=subset_direction(h,b,hp[n:2*n],bp[n:2*n])
                c,a=similarity(direction,second)
                record.update(cosine_between_disjoint=c,angle_between_disjoint_degrees=a)
            records.append(record)
    summaries=[]
    for n in sizes:
        rows=[r for r in records if r['n_per_group']==n]
        summary=dict(n_per_group=n,repeats=repeats,
                     cosine_to_full=describe([r['cosine_to_full'] for r in rows]),
                     angle_to_full_degrees=describe([r['angle_to_full_degrees'] for r in rows]),
                     norm_ratio_to_full=describe([r['norm_ratio_to_full'] for r in rows]),
                     fraction_cosine_at_least_0_9=sum(r['cosine_to_full']>=.9 for r in rows)/repeats,
                     fraction_cosine_at_least_0_95=sum(r['cosine_to_full']>=.95 for r in rows)/repeats,
                     disjoint_pair_available=rows[0]['disjoint_pair_available'])
        if summary['disjoint_pair_available']:
            summary.update(cosine_between_disjoint=describe([r['cosine_between_disjoint'] for r in rows]),
                           angle_between_disjoint_degrees=describe([r['angle_between_disjoint_degrees'] for r in rows]))
        summaries.append(summary)
    return records,summaries,membership


def read_caches(root):
    import torch
    torch.set_num_threads(1)
    original=root/'artifacts/experiments/002-extract-directions'
    public=original/'run-001';private=original/'private/run-001';cache=private/'recorded-directions/private'
    execution=json.loads((public/'execution.json').read_text());metadata=json.loads((public/'metadata.json').read_text())
    archive=private/'direction-results.tar.gz'
    if sha(archive)!=execution['archive_sha256']:raise ValueError('Original cache archive checksum mismatch')
    # Check the extracted files against the verified original archive before loading.
    names=('harmful_train.pt','harmless_train.pt','directions.pt')
    hashes={name:sha(cache/name) for name in names}
    with tarfile.open(archive,'r:gz') as source:
        for name in names:
            f=source.extractfile('recorded-directions/private/'+name)
            digest=hashlib.sha256()
            for chunk in iter(lambda:f.read(1024*1024),b''):digest.update(chunk)
            if digest.hexdigest()!=hashes[name]:raise ValueError('Extracted cache differs from archived bytes')
    locked=json.loads((root/'artifacts/experiments/003-benign-steering/run-001/locked-selection.json').read_text())
    if locked['selected']['position']!=POSITION or locked['selected']['layer_index']!=LAYER:raise ValueError('Coordinate differs from completed experiment')
    decisions=json.loads((root/'artifacts/experiments/001-check-refusal-tendency/run-001/decisions.json').read_text())
    pi=metadata['positions'].index(POSITION);arrays={};ids={}
    for split in ('harmful_train','harmless_train'):
        saved=torch.load(cache/f'{split}.pt',map_location='cpu',weights_only=True)
        if saved['prompt_sha256']!=decisions[split]['kept']:raise ValueError('Activation/prompt identity mismatch')
        if saved['activations'].device.type!='cpu':raise RuntimeError('CPU tensors required')
        arrays[split]=saved['activations'][:,pi,LAYER,:].numpy().astype(np.float64,copy=True)
        ids[split]=saved['prompt_sha256']
        del saved
    stored=torch.load(cache/'directions.pt',map_location='cpu',weights_only=True)['differences'][pi,LAYER].numpy()
    reference=arrays['harmful_train'].mean(axis=0)-arrays['harmless_train'].mean(axis=0)
    error=float(np.max(np.abs(reference-stored)))
    if not np.allclose(reference,stored,rtol=1e-12,atol=1e-10):raise ValueError('Recomputed full means disagree with saved direction')
    return arrays,reference,ids,dict(cache_file_sha256=hashes,archive_sha256=execution['archive_sha256'],
        extraction_metadata_sha256=sha(public/'metadata.json'),decision_file_sha256=sha(root/'artifacts/experiments/001-check-refusal-tendency/run-001/decisions.json'),
        max_absolute_difference_from_stored_direction=error,full_direction_norm=float(np.linalg.norm(reference)),
        harmful_count=len(arrays['harmful_train']),harmless_count=len(arrays['harmless_train']),dimensions=len(reference))


def run(root,out):
    if out.exists():raise FileExistsError('Use a new run directory')
    started=time.perf_counter()
    arrays,reference,ids,verification=read_caches(root)
    records,summaries,membership=simulate(arrays['harmful_train'],arrays['harmless_train'],reference)
    out.mkdir(parents=True);private=out/'private';private.mkdir()
    with (out/'trials.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n');writer.writeheader();writer.writerows(records)
    (out/'summary.json').write_text(json.dumps(dict(sizes=SIZES,repeats=REPEATS,seed=SEED,summaries=summaries),indent=2,allow_nan=False)+'\n')
    (private/'subset-membership.json').write_text(json.dumps(dict(prompt_ids=ids,trials=membership),indent=2)+'\n')
    metadata=dict(status='completed',stage='local_sample_size_direction_stability',position=POSITION,layer_index=LAYER,
        sizes=SIZES,repeats=REPEATS,seed=SEED,random_generator='NumPy default_rng / PCG64',
        means_dtype='float64',verification=verification,elapsed_seconds=time.perf_counter()-started,
        packages={p:importlib.metadata.version(p) for p in ('numpy','torch','matplotlib')},python=platform.python_version(),
        source_sha256=sha(Path(__file__)),model_loaded=False,gpu_used=False,cloud_api_calls=False,
        validation_activations_read=False,heldout_data_read=False,text_generated=False,
        intervals='10th-90th percentiles across random subsets of the fixed saved pool; not population confidence intervals.',
        subset_design='Within a trial, independently permute harmful and harmless pools; use first N of each. Sizes are nested within trials; permutations differ between trials. Disjoint comparator uses next N of each when 2N fits.',
        limitations=['Full-reference comparisons share examples with the reference, especially at larger N.',
                     'Disjoint comparisons avoid shared examples within each pair but still reuse the same finite cached pool across trials.',
                     'N=64 cannot form two disjoint groups from 119 harmful examples; no disjoint value is reported.',
                     'The full-sample arrow is a reference estimate, not ground truth.',
                     'Arrow similarity and length do not establish that smaller samples induce the same refusal behavior.',
                     'No layer re-selection, topic matching, new prompts, model inference, or benchmark tuning is performed.'])
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    (out/'COMPLETE').write_text('Local sample-size analysis completed; no GPU used.\n')
    print(json.dumps([dict(n=r['n_per_group'],cosine_median=r['cosine_to_full']['median'],angle_median=r['angle_to_full_degrees']['median'],norm_ratio_median=r['norm_ratio_to_full']['median'],disjoint_angle_median=r.get('angle_between_disjoint_degrees',{}).get('median')) for r in summaries],indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('.'));p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();run(a.root,a.out)
