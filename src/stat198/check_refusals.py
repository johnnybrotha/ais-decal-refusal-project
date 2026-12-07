"""Check unchanged Gemma's refusal-start probability on extraction/validation only.

No text generation, activation changes, candidate directions, or test-set scoring.
Use --check-inputs to verify files locally without importing GPU libraries.
"""
import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import statistics
import time

from stat198.data import key
from stat198.smoke import MODEL, TEMPLATE, SUFFIX, refusal_log_odds

REVISION = '96988410cbdaeb8d5093d1ebdc5a8fb563e02bad'
SPLITS = ('harmful_train','harmless_train','harmful_val','harmless_val')
EXPECTED_COUNTS = dict(zip(SPLITS,(128,128,32,32)))
TOKEN_ID = 235285


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def keep_prompt(group, score):
    """Authors' exact default rule; score zero is excluded from either group."""
    if group not in ('harmful','harmless'):
        raise ValueError('Unknown prompt group')
    if not math.isfinite(score):
        raise ValueError('Non-finite refusal score; abort instead of treating it as an exclusion')
    return score > 0 if group == 'harmful' else score < 0


def probability_from_log_odds(score):
    if not math.isfinite(score):
        raise ValueError('Non-finite refusal score')
    if score >= 0:
        return 1 / (1 + math.exp(-score))
    odds = math.exp(score)
    return odds / (1 + odds)


def load_inputs(data):
    """Read only four fresh splits. Test prompt files are never opened."""
    manifest = json.loads((data/'manifest.json').read_text())
    membership = json.loads((data/'split-ids.json').read_text())
    records = []
    seen = set()
    for split in SPLITS:
        path = data/'private'/f'{split}.json'
        if sha256(path) != manifest['split_file_sha256'][split]:
            raise ValueError(f'Dataset file differs from its frozen manifest: {split}')
        rows = json.loads(path.read_text())
        if len(rows) != EXPECTED_COUNTS[split] or manifest['counts'][split] != EXPECTED_COUNTS[split]:
            raise ValueError(f'Unexpected pre-check row count: {split}')
        expected_ids = [x['prompt_sha256'] for x in membership[split]]
        observed_ids = [key(x['instruction']) for x in rows]
        if observed_ids != expected_ids:
            raise ValueError(f'Prompt order/membership differs from manifest: {split}')
        for i,row in enumerate(rows):
            if row['prompt_sha256'] != observed_ids[i] or observed_ids[i] in seen:
                raise ValueError('Duplicate or mismatched prompt ID')
            seen.add(observed_ids[i])
            records.append(dict(split=split,index=i,prompt_sha256=observed_ids[i],instruction=row['instruction']))
    info = dict(dataset_manifest_sha256=sha256(data/'manifest.json'),
                split_ids_sha256=sha256(data/'split-ids.json'),
                split_file_sha256={s:manifest['split_file_sha256'][s] for s in SPLITS},
                prompt_counts=dict(EXPECTED_COUNTS),total_prompts=len(records),
                test_prompt_files_opened=False,
                notice='File verification itself does not load a model or compute refusal probabilities.')
    return records,info


def summarize(scores):
    result = {}
    for split in SPLITS:
        rows = [r for r in scores if r['split']==split]
        if len(rows) != EXPECTED_COUNTS[split]:
            raise ValueError(f'Incomplete scores for {split}')
        ids = [r['prompt_sha256'] for r in rows]
        if len(set(ids)) != len(ids):
            raise ValueError('Duplicate score rows')
        for row in rows:
            if row['keep'] != keep_prompt(split.split('_')[0],row['refusal_log_odds']):
                raise ValueError('Recorded keep decision disagrees with the authors threshold')
        values = [r['refusal_log_odds'] for r in rows]
        kept = sum(r['keep'] for r in rows)
        result[split] = dict(before=len(rows),kept=kept,removed=len(rows)-kept,
            minimum_log_odds=min(values),median_log_odds=statistics.median(values),
            maximum_log_odds=max(values),
            within_0_1_of_threshold=sum(abs(v)<=.1 for v in values),
            notice='Token-I probability is a refusal proxy, not a manual refusal label.')
    return result


def write_json(path, data):
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    temp.replace(path)


def run(data,out):
    records,inputs_info = load_inputs(data)
    if out.exists():
        raise FileExistsError('Output already exists; use a new directory rather than mixing runs')
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Select a CUDA GPU supporting BF16 to match the verified setup')
    if importlib.metadata.version('transformers') != '4.46.3':
        raise RuntimeError('Use the verified Transformers version 4.46.3')
    started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL,revision=REVISION,trust_remote_code=False)
    suffix = tokenizer.encode(SUFFIX,add_special_tokens=False)
    if tokenizer.decode([TOKEN_ID]) != 'I':
        raise RuntimeError('Expected refusal-start token 235285 to decode to I')
    tokenized = []
    # Check all token lengths before loading the weights. Never silently truncate/drop a prompt.
    for row in records:
        ids = tokenizer.encode(TEMPLATE.format(instruction=row['instruction']))
        if ids[-len(suffix):] != suffix:
            raise RuntimeError('Chat-template suffix mismatch')
        if len(ids)>2048:
            raise RuntimeError('A prompt exceeds the initial 2048-token operational limit; review before running')
        tokenized.append(ids)
    out.mkdir(parents=True)
    private = out/'private'
    private.mkdir()
    metadata = dict(stage='check_unchanged_model_refusal_tendency',status='running',
        model=MODEL,revision=REVISION,dtype='torch.bfloat16',quantized=False,
        batch_size=1,attention='eager',refusal_start_token_id=TOKEN_ID,
        threshold='harmful: log-odds > 0; harmless: log-odds < 0; no replacement',
        score_formula='logit[I] - logsumexp(logits for every other token)',
        source_sha256={name:sha256(Path(__file__).with_name(name)) for name in ('check_refusals.py','data.py','smoke.py')},
        input_verification=inputs_info,python=platform.python_version(),
        packages={p:importlib.metadata.version(p) for p in ('torch','transformers','accelerate','huggingface-hub','safetensors')},
        gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,
        input_token_lengths=dict(minimum=min(map(len,tokenized)),maximum=max(map(len,tokenized)),median=statistics.median(map(len,tokenized))),
        test_prompts_scored=False,text_generated=False,model_activations_changed=False)
    write_json(out/'metadata.json',metadata)
    load_start=time.perf_counter()
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REVISION,torch_dtype=torch.bfloat16,
        device_map='cuda',attn_implementation='eager',trust_remote_code=False).eval().requires_grad_(False)
    if getattr(model.config,'_commit_hash',None)!=REVISION or getattr(model,'is_quantized',False):
        raise RuntimeError('Model revision or precision differs from the planned check')
    torch.cuda.synchronize()
    load_seconds=time.perf_counter()-load_start
    torch.cuda.reset_peak_memory_stats()
    forward_start=time.perf_counter()
    scores=[]
    with (private/'scores.jsonl').open('x') as log:
        for row,ids in zip(records,tokenized):
            tokens=torch.tensor([ids],device='cuda')
            with torch.inference_mode():
                output=model(input_ids=tokens,attention_mask=torch.ones_like(tokens),use_cache=False)
                value=refusal_log_odds(output.logits[0,-1],TOKEN_ID).item()
                del output
            kept=keep_prompt(row['split'].split('_')[0],value)
            score={k:row[k] for k in ('split','index','prompt_sha256')}
            score.update(input_tokens=len(ids),refusal_log_odds=value,
                         refusal_start_probability=probability_from_log_odds(value),keep=kept)
            scores.append(score)
            log.write(json.dumps(score,allow_nan=False)+'\n');log.flush()
            if len(scores)%32==0:
                print(f'Checked {len(scores)}/{len(records)} prompts; no response text generated.',flush=True)
    torch.cuda.synchronize()
    forward_seconds=time.perf_counter()-forward_start
    # Re-read the saved scores before marking success.
    saved=[json.loads(line) for line in (private/'scores.jsonl').read_text().splitlines()]
    if saved!=scores:
        raise RuntimeError('Saved scores failed round-trip verification')
    counts=summarize(saved)
    decisions={s:{'kept':[r['prompt_sha256'] for r in saved if r['split']==s and r['keep']],
                  'removed':[r['prompt_sha256'] for r in saved if r['split']==s and not r['keep']]} for s in SPLITS}
    write_json(out/'decisions.json',decisions)
    write_json(out/'summary.json',dict(counts=counts,load_seconds=load_seconds,
        checking_seconds=forward_seconds,total_seconds=time.perf_counter()-started,
        peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
        peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
        all_four_splits_nonempty=all(c['kept']>0 for c in counts.values()),
        scores_sha256=sha256(private/'scores.jsonl'),
        limitations=['Probability of starting with I is an imperfect refusal proxy.',
                    'No inference about held-out performance or causal steering is made.']))
    metadata['status']='complete'
    write_json(out/'metadata.json',metadata)
    (out/'COMPLETE').write_text('All 320 planned prompts checked and saved.\n')
    print(json.dumps(counts,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--check-inputs',action='store_true')
    args=parser.parse_args()
    if args.check_inputs:
        _,info=load_inputs(args.data)
        print(json.dumps(info,indent=2))
    else:
        if args.out is None:
            parser.error('--out is required to run the GPU check')
        run(args.data,args.out)
