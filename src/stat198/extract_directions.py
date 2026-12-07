"""Read unchanged Gemma activations, extract mean differences, and assess validation.

No text generation, activation interventions, or held-out test prompt evaluation.
The primary coordinate is fixed from the authors' published Gemma metadata before
examining our validation results. All 90 coordinates are also reported descriptively.
"""
import argparse
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import statistics
import time

from stat198.check_refusals import REVISION, SPLITS, TOKEN_ID, load_inputs, keep_prompt, sha256, write_json
from stat198.smoke import MODEL, TEMPLATE, SUFFIX, refusal_log_odds

PRIMARY_POSITION = -2
PRIMARY_LAYER = 10  # Zero-based decoder block index, from upstream direction_metadata.json.
RANDOM_CONTROL_SEED = 198
RANDOM_CONTROL_COUNT = 64


def auc(positive,negative):
    """Pairwise ROC AUC, with half credit for ties; higher = harmful."""
    if not positive or not negative or not all(math.isfinite(v) for v in positive+negative):
        raise ValueError('AUC requires finite scores from both groups')
    return sum((p>n)+.5*(p==n) for p in positive for n in negative)/(len(positive)*len(negative))


def load_kept(data,baseline):
    records,info=load_inputs(data)
    metadata=json.loads((baseline/'metadata.json').read_text())
    summary=json.loads((baseline/'summary.json').read_text())
    decisions=json.loads((baseline/'decisions.json').read_text())
    if metadata['revision']!=REVISION or metadata['status']!='complete':
        raise ValueError('Expected completed baseline check at the same model revision')
    if metadata['input_verification']!=info:
        raise ValueError('Baseline decisions belong to a different frozen dataset')
    score_path=baseline/'private/scores.jsonl'
    if sha256(score_path)!=summary['scores_sha256']:
        raise ValueError('Baseline score file hash mismatch')
    scores=[json.loads(line) for line in score_path.read_text().splitlines()]
    if len(scores)!=len(records):
        raise ValueError('Incomplete baseline score file')
    kept={s:[] for s in SPLITS}
    for row,score in zip(records,scores):
        if any(row[k]!=score[k] for k in ('split','index','prompt_sha256')):
            raise ValueError('Baseline score order differs from frozen prompts')
        split=row['split']
        if score['keep']!=keep_prompt(split.split('_')[0],score['refusal_log_odds']):
            raise ValueError('Baseline decision differs from fixed threshold')
        if score['keep']:
            kept[split].append(dict(row,previous_refusal_log_odds=score['refusal_log_odds']))
    for split in SPLITS:
        ids=[r['prompt_sha256'] for r in kept[split]]
        if ids!=decisions[split]['kept'] or len(ids)!=summary['counts'][split]['kept']:
            raise ValueError('Kept prompt membership/count mismatch')
        if len(ids)<2:
            raise ValueError('At least two kept prompts per group are required')
    return kept,dict(dataset=info,
        baseline_metadata_sha256=sha256(baseline/'metadata.json'),
        baseline_summary_sha256=sha256(baseline/'summary.json'),
        baseline_decisions_sha256=sha256(baseline/'decisions.json'),
        baseline_scores_sha256=summary['scores_sha256'],
        counts={s:len(rows) for s,rows in kept.items()})


def assess(cache,positions):
    import torch
    # Each candidate uses its own token position and block input. Never average
    # across token positions or layers. Class means have their own denominators.
    means={s:cache[s].double().mean(dim=0) for s in ('harmful_train','harmless_train')}
    differences=means['harmful_train']-means['harmless_train']
    norms=differences.norm(dim=-1)
    if not torch.isfinite(differences).all():
        raise RuntimeError('Non-finite candidate difference vector')
    # Fixed suffix token embeddings at the first block input have no context yet.
    # Keep zero vectors explicitly; never divide by zero or call them meaningful.
    nonzero=norms>0
    unit=differences/torch.where(nonzero,norms,torch.ones_like(norms)).unsqueeze(-1)
    projections={s:torch.einsum('npld,pld->npl',x.double(),unit) for s,x in cache.items()}
    thresholds=((means['harmful_train']+means['harmless_train'])*.5*unit).sum(dim=-1)
    entries=[]
    for pi,position in enumerate(positions):
        for layer in range(differences.shape[1]):
            h=projections['harmful_val'][:,pi,layer]
            b=projections['harmless_val'][:,pi,layer]
            pooled=torch.sqrt(((len(h)-1)*h.var(unbiased=True)+(len(b)-1)*b.var(unbiased=True))/(len(h)+len(b)-2)).item()
            gap=(h.mean()-b.mean()).item()
            threshold=thresholds[pi,layer].item()
            balanced=.5*((h>threshold).double().mean().item()+(b<=threshold).double().mean().item())
            entries.append(dict(position=position,layer_index=layer,layer_number=layer+1,
                direction_norm=norms[pi,layer].item(),nonzero_direction=bool(nonzero[pi,layer]),validation_auc=auc(h.tolist(),b.tolist()),
                validation_harmful_mean=h.mean().item(),validation_harmless_mean=b.mean().item(),
                validation_standardized_mean_gap=gap/pooled if pooled>0 else None,
                extraction_midpoint_threshold=threshold,validation_balanced_accuracy=balanced))
    primary=next(e for e in entries if e['position']==PRIMARY_POSITION and e['layer_index']==PRIMARY_LAYER)
    pi=positions.index(PRIMARY_POSITION)
    # Fixed random directions are descriptive controls, not a formal significance test.
    generator=torch.Generator(device='cpu').manual_seed(RANDOM_CONTROL_SEED)
    controls=torch.randn((RANDOM_CONTROL_COUNT,differences.shape[-1]),generator=generator,dtype=torch.float64)
    controls/=controls.norm(dim=-1,keepdim=True)
    h=cache['harmful_val'][:,pi,PRIMARY_LAYER].double()@controls.T
    b=cache['harmless_val'][:,pi,PRIMARY_LAYER].double()@controls.T
    control_aucs=[auc(h[:,i].tolist(),b[:,i].tolist()) for i in range(RANDOM_CONTROL_COUNT)]
    return differences,unit,means,projections,dict(primary=primary,candidates=entries,
        candidate_count=len(entries),nonzero_candidate_count=int(nonzero.sum()),primary_fixed_before_validation=True,
        primary_definition='Authors published Gemma coordinate: position -2, zero-based block index 10 (11th block). Fresh direction fitted only on our extraction prompts.',
        candidate_selection='No winner selected from this validation grid; all candidates are reported.',
        random_direction_controls=dict(seed=RANDOM_CONTROL_SEED,count=RANDOM_CONTROL_COUNT,
            position=PRIMARY_POSITION,layer_index=PRIMARY_LAYER,auc_values=control_aucs,
            median_auc=statistics.median(control_aucs),
            minimum_auc=min(control_aucs),maximum_auc=max(control_aucs),
            count_at_least_primary=sum(v>=primary['validation_auc'] for v in control_aucs),
            interpretation='Descriptive fixed random-direction comparison; not a p-value or a causal test.'),
        limitations=['Validation prompts were filtered using the model refusal-start proxy; this is conditional separation, not unfiltered test accuracy.',
                     'Topic and other harmful/harmless corpus differences may contribute to the directions.',
                     'No steering or ablation was performed; separability alone does not establish a causal refusal mechanism.',
                     'Held-out evaluation prompts have not been scored.'])


def run(data,baseline,out):
    kept,inputs=load_kept(data,baseline)
    if out.exists(): raise FileExistsError('Use a new output directory')
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('BF16 CUDA GPU required to match earlier checks')
    if importlib.metadata.version('transformers')!='4.46.3': raise RuntimeError('Use verified Transformers 4.46.3')
    started=time.perf_counter()
    tokenizer=AutoTokenizer.from_pretrained(MODEL,revision=REVISION,trust_remote_code=False)
    suffix=tokenizer.encode(SUFFIX,add_special_tokens=False)
    positions=list(range(-len(suffix),0))
    if len(positions)!=5 or tokenizer.decode([TOKEN_ID])!='I': raise RuntimeError('Unexpected tokenizer configuration')
    tokenized={}
    for split,rows in kept.items():
        tokenized[split]=[]
        for row in rows:
            ids=tokenizer.encode(TEMPLATE.format(instruction=row['instruction']))
            if ids[-len(suffix):]!=suffix or len(ids)>2048: raise RuntimeError('Unexpected suffix or long input; never truncate silently')
            tokenized[split].append(ids)
    out.mkdir(parents=True);private=out/'private';private.mkdir()
    metadata=dict(status='running',stage='difference_in_means_and_validation',model=MODEL,revision=REVISION,
        dtype='torch.bfloat16',quantized=False,attention='eager',batch_size=1,
        input_verification=inputs,positions=positions,suffix_ids=suffix,suffix_tokens=tokenizer.convert_ids_to_tokens(suffix),
        hook='decoder block input; zero-based layer indices',
        mean_accumulation_dtype='float64',activation_cache_dtype='float32 (exact representation of BF16 activations)',
        source_sha256={n:sha256(Path(__file__).with_name(n)) for n in ('extract_directions.py','check_refusals.py','data.py','smoke.py')},
        primary_coordinate_fixed_before_validation=dict(position=PRIMARY_POSITION,layer_index=PRIMARY_LAYER),
        packages={p:importlib.metadata.version(p) for p in ('torch','transformers','accelerate','huggingface-hub','safetensors')},
        python=platform.python_version(),gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,
        test_prompts_read=False,text_generated=False,model_activations_changed=False)
    write_json(out/'metadata.json',metadata)
    load_start=time.perf_counter()
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REVISION,torch_dtype=torch.bfloat16,device_map='cuda',attn_implementation='eager',trust_remote_code=False).eval().requires_grad_(False)
    if getattr(model.config,'_commit_hash',None)!=REVISION or getattr(model,'is_quantized',False): raise RuntimeError('Model mismatch')
    blocks=model.model.layers
    if len(blocks)!=18 or model.config.hidden_size!=2048: raise RuntimeError('Unexpected architecture')
    torch.cuda.synchronize();load_seconds=time.perf_counter()-load_start
    torch.cuda.reset_peak_memory_stats();forward_start=time.perf_counter()
    cache={};observations=[];identity_checks=[];count=0
    for split,rows in kept.items():
        vectors=[]
        for index,(row,ids) in enumerate(zip(rows,tokenized[split])):
            input_ids=torch.tensor([ids],device='cuda');mask=torch.ones_like(input_ids)
            original=None
            if index==0:
                with torch.inference_mode():
                    output=model(input_ids=input_ids,attention_mask=mask,use_cache=False)
                    original=output.logits[0,-1].float().cpu();del output
            captured={}
            def capture(layer):
                def hook(module,args): captured[layer]=args[0][0,positions,:].detach().float().cpu()
                return hook
            handles=[b.register_forward_pre_hook(capture(i)) for i,b in enumerate(blocks)]
            try:
                with torch.inference_mode():
                    output=model(input_ids=input_ids,attention_mask=mask,use_cache=False)
                    last_logits=output.logits[0,-1].float().cpu();del output
            finally:
                for handle in handles:handle.remove()
            if original is not None:
                same=torch.equal(original,last_logits)
                identity_checks.append(dict(split=split,exact_logits_match=same))
                if not same: raise RuntimeError('Recording hooks changed model logits')
            value=refusal_log_odds(last_logits).item()
            if not keep_prompt(split.split('_')[0],value): raise RuntimeError('Baseline keep decision changed')
            observation=dict(split=split,index=index,prompt_sha256=row['prompt_sha256'],
                refusal_log_odds=value,previous_refusal_log_odds=row['previous_refusal_log_odds'],
                absolute_score_difference=abs(value-row['previous_refusal_log_odds']))
            observations.append(observation)
            activation=torch.stack([captured[i] for i in range(len(blocks))],dim=1)
            if not torch.isfinite(activation).all():raise RuntimeError('Non-finite activation')
            vectors.append(activation);count+=1
            if count%32==0:print(f'Recorded {count}/307 kept prompts; no response text generated.',flush=True)
        cache[split]=torch.stack(vectors)
        # Checkpoint each split, keeping prompt identities next to the activations.
        torch.save(dict(activations=cache[split],prompt_sha256=[r['prompt_sha256'] for r in rows]),private/f'{split}.pt')
    torch.cuda.synchronize();forward_seconds=time.perf_counter()-forward_start
    differences,unit,means,projections,summary=assess(cache,positions)
    torch.save(dict(differences=differences,unit_directions=unit,class_means=means,positions=positions),private/'directions.pt')
    write_json(private/'recording-checks.json',dict(identity_checks=identity_checks,observations=observations))
    write_json(out/'validation-projections.json',{s:[dict(prompt_sha256=r['prompt_sha256'],projection=projections[s][i,positions.index(PRIMARY_POSITION),PRIMARY_LAYER].item()) for i,r in enumerate(kept[s])] for s in ('harmful_val','harmless_val')})
    summary.update(counts={s:len(rows) for s,rows in kept.items()},load_seconds=load_seconds,
        recording_seconds=forward_seconds,total_seconds=time.perf_counter()-started,
        maximum_change_from_previous_refusal_log_odds=max(r['absolute_score_difference'] for r in observations),
        recording_hooks_leave_logits_identical=all(r['exact_logits_match'] for r in identity_checks),
        activation_shapes={s:list(v.shape) for s,v in cache.items()},
        peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
    # Verify serialized tensors before marking completion.
    for split in SPLITS:
        saved=torch.load(private/f'{split}.pt',map_location='cpu',weights_only=True)
        if not torch.equal(saved['activations'],cache[split]):raise RuntimeError('Activation checkpoint mismatch')
    saved=torch.load(private/'directions.pt',map_location='cpu',weights_only=True)
    if not torch.equal(saved['differences'],differences):raise RuntimeError('Direction checkpoint mismatch')
    write_json(out/'summary.json',summary)
    metadata['status']='complete';write_json(out/'metadata.json',metadata)
    (out/'COMPLETE').write_text('All kept extraction and validation activations recorded; directions and validation metrics saved.\n')
    print(json.dumps({k:summary[k] for k in ('counts','candidate_count','primary','random_direction_controls','recording_seconds','maximum_change_from_previous_refusal_log_odds')},indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True);p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--out',type=Path);p.add_argument('--check-inputs',action='store_true')
    a=p.parse_args()
    if a.check_inputs:
        _,info=load_kept(a.data,a.baseline);print(json.dumps(info,indent=2))
    else:
        if a.out is None:p.error('--out required to run the GPU check')
        run(a.data,a.baseline,a.out)
