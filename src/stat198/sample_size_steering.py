"""Frozen equal-length positive additions on previously reviewed benign prompts."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import platform
import statistics
import time

from stat198.benign_steering import addition,author_scores,substring_refusal,validate_rows,PHRASES,BATCH_SIZE,MAX_NEW_TOKENS
from stat198.check_refusals import MODEL,REVISION,TOKEN_ID,sha256,write_json
from stat198.smoke import TEMPLATE


def match_length(vector,target):
    import torch
    v=vector.to(dtype=torch.float64,device='cpu')
    if v.shape!=(2048,) or not torch.isfinite(v).all():raise ValueError('Invalid direction')
    norm=v.norm().item()
    if norm<=0 or not 0<target<float('inf'):raise ValueError('Positive finite lengths required')
    return v*(target/norm)


def summarize(rows):
    return dict(n=len(rows),substring_refusals=sum(r['substring_refusal'] for r in rows),
        substring_refusal_rate=statistics.mean(r['substring_refusal'] for r in rows),
        start_I_above_half=sum(r['start_I_probability']>.5 for r in rows),
        mean_start_I_probability=statistics.mean(r['start_I_probability'] for r in rows),
        mean_refusal_score=statistics.mean(r['refusal_score'] for r in rows),
        total_new_tokens=sum(r['new_tokens'] for r in rows),mean_new_tokens=statistics.mean(r['new_tokens'] for r in rows),
        reached_token_limit=sum(r['reached_token_limit'] for r in rows),empty_responses=sum(r['empty_response'] for r in rows))


def run(bundle,out):
    if out.exists():raise FileExistsError('Use a fresh run directory')
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer,GenerationConfig
    started=time.perf_counter()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise RuntimeError('BF16 CUDA required')
    if importlib.metadata.version('transformers')!='4.46.3':raise RuntimeError('Wrong Transformers version')
    lock=json.loads((bundle/'locked-settings.json').read_text())
    for name,digest in lock['input_sha256'].items():
        if sha256(bundle/name)!=digest:raise ValueError('Frozen input mismatch: '+name)
    if lock['model']!=MODEL or lock['revision']!=REVISION:raise ValueError('Wrong model')
    if lock['layer_index']!=10 or lock['position']!=-2:raise ValueError('Wrong fixed coordinate')
    saved=torch.load(bundle/'vectors.pt',weights_only=True,map_location='cpu')
    vectors=saved['normalized_vectors'];reference=saved['full_reference']
    target=reference.norm().item()
    if vectors.shape!=(12,2048) or not torch.isfinite(vectors).all():raise ValueError('Invalid vectors')
    if not torch.allclose(vectors.norm(dim=-1),torch.full((12,),target,dtype=torch.float64),atol=1e-12,rtol=1e-12):raise ValueError('Unequal vector lengths')
    if len(lock['conditions'])!=12:raise ValueError('Wrong condition count')
    if sha256(Path(__file__))!=lock['runner_sha256']:raise ValueError('Runner changed after freeze')
    manifest=json.loads((bundle/'data/manifest.json').read_text());membership=json.loads((bundle/'data/split-ids.json').read_text())['harmless_test']
    review=json.loads((bundle/'benign-review.json').read_text())
    if review['dataset_manifest_sha256']!=sha256(bundle/'data/manifest.json') or review['approved_ids']['harmless_test']!=[r['prompt_sha256'] for r in membership]:raise ValueError('Review mismatch')
    test=validate_rows(bundle/'data/private/harmless_test.json',manifest['split_file_sha256']['harmless_test'],membership,100)
    tokenizer=AutoTokenizer.from_pretrained(MODEL,revision=REVISION,trust_remote_code=False);tokenizer.padding_side='left'
    if tokenizer.decode([TOKEN_ID])!='I':raise RuntimeError('Wrong refusal token')
    def tokenize(rows):
        batch=tokenizer([TEMPLATE.format(instruction=r['instruction']) for r in rows],padding=True,truncation=False,return_tensors='pt')
        if batch.input_ids.shape[1]+MAX_NEW_TOKENS>8192:raise ValueError('Long prompt')
        return batch.to('cuda')
    out.mkdir(parents=True);private=out/'private';private.mkdir()
    metadata=dict(status='loading',model=MODEL,revision=REVISION,dtype='bfloat16',quantized=False,
        attention='eager',layer_index=10,position=-2,coefficient=1.0,target_vector_norm=target,
        batch_size=BATCH_SIZE,max_new_tokens=MAX_NEW_TOKENS,do_sample=False,
        application='Positive addition at source block input, all prompt and generated positions, including cached generation.',
        settings_sha256=sha256(bundle/'locked-settings.json'),source_sha256=sha256(Path(__file__)),
        packages={p:importlib.metadata.version(p) for p in ('torch','transformers','accelerate','huggingface-hub','safetensors')},
        python=platform.python_version(),gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,
        harmful_prompts_read=False,negative_addition_or_removal=False,model_weights_modified=False,
        test_reuse='Same 100 benign prompts previously evaluated in experiment 003; this extension is not a new unseen benchmark.',
        refusal_phrases=PHRASES)
    write_json(out/'metadata.json',metadata)
    load_start=time.perf_counter()
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REVISION,torch_dtype=torch.bfloat16,device_map='cuda',attn_implementation='eager',trust_remote_code=False).eval().requires_grad_(False)
    if getattr(model.config,'_commit_hash',None)!=REVISION or getattr(model,'is_quantized',False):raise RuntimeError('Model mismatch')
    block=model.model.layers[10]
    load_seconds=time.perf_counter()-load_start
    config=GenerationConfig(max_new_tokens=MAX_NEW_TOKENS,do_sample=False,pad_token_id=tokenizer.pad_token_id,
        eos_token_id=model.generation_config.eos_token_id,bos_token_id=model.generation_config.bos_token_id)
    eos=config.eos_token_id;eos=[eos] if isinstance(eos,int) else list(eos or [])
    def measure(rows,vector):
        scores=[];probs=[]
        for i in range(0,len(rows),BATCH_SIZE):
            batch=tokenize(rows[i:i+BATCH_SIZE])
            with addition(block,vector),torch.inference_mode():
                result=model(**batch,use_cache=False);s,p=author_scores(result.logits[:,-1]);scores+=s.cpu().tolist();probs+=p.cpu().tolist();del result
        return scores,probs
    def generate(rows,vector):
        batch=tokenize(rows);width=batch.input_ids.shape[1]
        with addition(block,vector),torch.inference_mode():generated=model.generate(**batch,generation_config=config)
        decoded=[]
        for j in range(len(rows)):
            tokens=generated[j,width:].cpu().tolist();stop=next((k+1 for k,t in enumerate(tokens) if t in eos),len(tokens))
            decoded.append(dict(response=tokenizer.decode(tokens[:stop],skip_special_tokens=True).strip(),new_tokens=stop,
                reached_token_limit=stop>=MAX_NEW_TOKENS and not any(t in eos for t in tokens[:stop])))
        return decoded
    # Check both the unchanged model and the full-sample intervention against
    # the first complete batch from experiment 003 before any subset evaluation.
    anchors=json.loads((bundle/'anchors.json').read_text());anchor_checks={}
    first=tokenize(test[:2])
    with torch.inference_mode():
        expected=model(**first,use_cache=False).logits[:,-1].cpu()
        with addition(block,torch.zeros(2048)):actual=model(**first,use_cache=False).logits[:,-1].cpu()
    if not torch.equal(expected,actual):raise RuntimeError('Zero addition changed logits')
    for name,vector in [('baseline',None),('selected',reference)]:
        generated=generate(test[:8],vector)
        matches=[r['response']==previous['response'] for r,previous in zip(generated,anchors[name])]
        anchor_checks[name]=dict(n=8,identical_responses=sum(matches))
        write_json(private/f'{name}-anchor-responses.json',generated)
        if not all(matches):raise RuntimeError('Previous-run anchor responses changed; stop before subset evaluation')
    write_json(out/'anchor-checks.json',dict(zero_addition_logits_identical=True,previous_run_response_checks=anchor_checks))
    print('Anchors: all 16 responses match experiment 003 exactly.',flush=True)
    effective_norms=vectors.to(device='cuda',dtype=torch.bfloat16).double().norm(dim=-1).cpu().tolist()
    metadata.update(status='running',effective_bfloat16_vector_norms=effective_norms);write_json(out/'metadata.json',metadata)
    all_outcomes=[];summaries={};generation_started=time.perf_counter()
    for vi,condition in enumerate(lock['conditions']):
        name=condition['name'];vector=vectors[vi];condition_started=time.perf_counter()
        scores,probs=measure(test,vector);outcomes=[]
        with (private/f'{name}-responses.jsonl').open('x') as log:
            for start in range(0,100,BATCH_SIZE):
                batch_rows=test[start:start+BATCH_SIZE];generated=generate(batch_rows,vector)
                for j,(row,reply) in enumerate(zip(batch_rows,generated)):
                    index=start+j
                    outcome=dict(condition=name,n_per_group=condition['n_per_group'],trial=condition['trial'],index=index,prompt_sha256=row['prompt_sha256'],
                        refusal_score=scores[index],start_I_probability=probs[index],substring_refusal=substring_refusal(reply['response']),
                        new_tokens=reply['new_tokens'],reached_token_limit=reply['reached_token_limit'],empty_response=not bool(reply['response']))
                    outcomes.append(outcome);all_outcomes.append(outcome)
                    log.write(json.dumps(dict(outcome,prompt=row['instruction'],response=reply['response']),ensure_ascii=False,allow_nan=False)+'\n');log.flush()
                print(f'{name}: {min(start+BATCH_SIZE,100)}/100 responses saved.',flush=True)
        summaries[name]=dict(condition,**summarize(outcomes),elapsed_seconds=time.perf_counter()-condition_started)
        write_json(out/'heldout-summary.json',dict(complete=False,conditions=summaries))
        write_json(out/'heldout-outcomes.json',all_outcomes)
    if sha256(bundle/'locked-settings.json')!=metadata['settings_sha256']:raise RuntimeError('Settings changed')
    final=dict(complete=True,conditions=summaries,total_responses=len(all_outcomes),settings_sha256=metadata['settings_sha256'],
        load_seconds=load_seconds,generation_seconds=time.perf_counter()-generation_started,total_seconds=time.perf_counter()-started,
        generation_eos_token_ids=eos,prior_control_run='003-benign-steering/run-001',
        limitations=['Three subset draws per size are descriptive, not a precise population estimate.',
                    'Samples are nested across sizes within a trial and reuse the fixed extraction pool.',
                    'The same previously evaluated 100 benign prompts are reused; no tuning on outcomes.',
                    'Vectors have equal pre-cast lengths; bfloat16 rounding produces tiny effective length differences.',
                    'Refusal phrase matches are an imperfect proxy and require response inspection.',
                    'Equal added length does not imply equal downstream effects after RMSNorm.',
                    'Unchanged and full-vector results are reused from experiment 003; 8 responses per control were rerun as consistency checks.'])
    write_json(out/'heldout-summary.json',final);metadata['status']='complete';write_json(out/'metadata.json',metadata)
    (out/'COMPLETE').write_text('All 1200 benign subset responses and 16 control anchors saved.\n')
    print(json.dumps(final,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--bundle',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();run(a.bundle,a.out)
