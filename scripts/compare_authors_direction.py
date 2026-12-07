"""Compare two saved Gemma directions on CPU; no model loading or inference."""
import argparse,hashlib,json,math,platform,subprocess
from pathlib import Path
import numpy as np
import torch


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(root,out):
    if out.exists():raise FileExistsError('Preserve existing comparison; use a new output path')
    reference=root/'reference';commit=subprocess.check_output(['git','-C',str(reference),'rev-parse','HEAD'],text=True).strip()
    pinned=json.loads((root/'artifacts/datasets/seed-198-v1/manifest.json').read_text())['upstream_commit']
    if commit!=pinned:raise ValueError('Unexpected upstream revision')
    rel='pipeline/runs/gemma-2b-it';base=reference/rel
    author_paths=[base/'direction.pt',base/'direction_metadata.json',base/'generate_directions/mean_diffs.pt']
    for path in author_paths:
        tracked=subprocess.check_output(['git','-C',str(reference),'show',commit+':'+str(path.relative_to(reference))])
        if tracked!=path.read_bytes():raise ValueError('Author artifact differs from pinned Git contents')
    coordinate=json.loads((base/'direction_metadata.json').read_text());assert coordinate=={'pos':-2,'layer':10}
    author=torch.load(base/'direction.pt',map_location='cpu',weights_only=True)
    candidates=torch.load(base/'generate_directions/mean_diffs.pt',map_location='cpu',weights_only=True)
    assert candidates.shape==(5,18,2048) and torch.equal(author,candidates[-2,10])
    ours_path=root/'artifacts/experiments/002-extract-directions/private/run-001/recorded-directions/private/directions.pt'
    ours_saved=torch.load(ours_path,map_location='cpu',weights_only=True)
    assert ours_saved['positions']==[-5,-4,-3,-2,-1]
    ours=ours_saved['differences'][ours_saved['positions'].index(-2),10]
    selection=root/'artifacts/experiments/003-benign-steering/run-001/locked-selection.json';lock=json.loads(selection.read_text())
    assert lock['selected']['layer_index']==10 and lock['selected']['position']==-2
    locked=root/'artifacts/experiments/003-benign-steering/private/run-001/benign-results/private/locked-vectors.pt'
    assert sha(locked)==lock['vectors_sha256']
    intervention=torch.load(locked,map_location='cpu',weights_only=True)
    assert torch.equal(ours,intervention['selected'])
    extraction=root/'artifacts/experiments/002-extract-directions/run-001/metadata.json'
    extraction_meta=json.loads(extraction.read_text())
    a=author.double();o=ours.double()
    assert a.shape==o.shape==(2048,) and torch.isfinite(a).all() and torch.isfinite(o).all() and a.norm()>0 and o.norm()>0
    an=a.norm().item();on=o.norm().item();cos=float(torch.dot(a,o)/(an*on));angle=math.degrees(math.acos(max(-1,min(1,cos))))
    na=a.numpy();no=o.numpy();np_cos=float(np.dot(na,no)/(np.linalg.norm(na)*np.linalg.norm(no)))
    unit_a=a/an;unit_o=o/on
    independent_angle=math.degrees(math.atan2((unit_o-cos*unit_a).norm().item(),cos))
    assert abs(cos-np_cos)<1e-12 and abs(angle-independent_angle)<1e-10
    assert not torch.equal(a,o)
    result=dict(status='complete',model='google/gemma-2b-it',dimensions=2048,position=-2,layer_index=10,layer_number=11,
        comparison='Our full-sample learned vector against the authors saved selected Gemma vector; no rescaling, sign flipping, rotation, or coordinate fitting before comparison.',
        cosine_similarity=cos,angle_degrees=angle,identical_tensor_values=torch.equal(a,o),
        authors_vector_norm=an,our_vector_norm=on,our_to_authors_norm_ratio=on/an,norm_difference_percent=100*(on/an-1),
        l2_difference=(o-a).norm().item(),relative_l2_difference_to_authors=((o-a).norm()/a.norm()).item(),max_absolute_coordinate_difference=(o-a).abs().max().item(),
        unit_vector_l2_difference=(unit_o-unit_a).norm().item(),our_training_counts=extraction_meta['input_verification']['counts'],
        provenance=dict(upstream_commit=commit,authors_selected_vector_url=f'https://github.com/andyrdt/refusal_direction/blob/{commit}/{rel}/direction.pt',
            authors_coordinate_url=f'https://github.com/andyrdt/refusal_direction/blob/{commit}/{rel}/direction_metadata.json',
            authors_file_sha256={str(p.relative_to(reference)):sha(p) for p in author_paths},our_direction_file_sha256=sha(ours_path),
            our_extraction_metadata_sha256=sha(extraction),our_intervention_vector_file_sha256=sha(locked),our_selection_sha256=sha(selection),
            comparison_script_sha256=sha(Path(__file__)),our_model_revision=extraction_meta['revision']),
        verification=dict(authors_files_match_pinned_git=True,authors_vector_equals_saved_candidate_at_selected_coordinate=True,
            our_vector_equals_vector_used_for_main_steering=True,torch_and_numpy_cosines_agree=True,independent_angle_formula_agrees=True),
        limitations=['Cosine 0.9903 is geometric alignment, not 99 percent identical coordinates, variance explained, or equal behavior.',
                     'Fresh draws from the same corpora can overlap the authors prompts; this is not an entirely disjoint-sample comparison.',
                     'The authors exact post-filter prompt identities and model-weight revision are not established by the saved selected-vector metadata.',
                     'No model inference, new behavioral test, layer reselection, or benchmark tuning was performed.'],
        computation=dict(device='cpu',dtype='float64',torch=torch.__version__,numpy=np.__version__,python=platform.python_version(),model_loaded=False,gpu_used=False))
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:result[k] for k in ['cosine_similarity','angle_degrees','authors_vector_norm','our_vector_norm','norm_difference_percent','l2_difference','identical_tensor_values']},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('.'));p.add_argument('--out',type=Path,required=True);a=p.parse_args();compare(a.root,a.out)
