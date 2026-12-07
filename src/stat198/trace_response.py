"""Record an existing benign response; positive addition only, no new selection."""
import argparse
import contextlib
import importlib.metadata
import json
from pathlib import Path
import platform
import time
from stat198.check_refusals import MODEL,REVISION,sha256,write_json
from stat198.smoke import TEMPLATE


class RecordingAddition(contextlib.AbstractContextManager):
    """Capture source-block input/output without modifying the pre-add capture."""
    def __init__(self,block,vector,row=0,all_positions=False):
        self.block=block;self.vector=vector;self.row=row;self.all_positions=all_positions
        self.before=[];self.after=[];self.output=[];self.handles=[]
    def capture(self,x):
        value=x[self.row] if self.all_positions else x[self.row,-1]
        return value.detach().float().cpu().clone()
    def __enter__(self):
        def pre(module,args):
            x=args[0];self.before.append(self.capture(x))
            y=x if self.vector is None else x+self.vector.to(x)
            self.after.append(self.capture(y))
            return (y,*args[1:])
        def post(module,args,result):
            self.output.append(self.capture(result[0] if isinstance(result,tuple) else result))
        self.handles=[self.block.register_forward_pre_hook(pre),self.block.register_forward_hook(post)]
        return self
    def __exit__(self,*args):
        for h in self.handles:h.remove()


def metrics(values,unit):
    import torch
    values=values.double();projection=values@unit.double();norm=values.norm(dim=-1)
    if not torch.isfinite(values).all() or not (norm>0).all():raise ValueError('Invalid trace')
    return dict(projection=projection.tolist(),cosine=(projection/norm).tolist(),activation_norm=norm.tolist())


def token_rows(tokenizer,ids):
    rows=[];previous=''
    for i,token in enumerate(ids):
        text=tokenizer.decode(ids[:i+1],skip_special_tokens=True)
        if not text.startswith(previous):raise ValueError('Non-monotonic character decoding; need explicit offset handling')
        rows.append(dict(step=i+1,next_token_id=token,token_piece=tokenizer.convert_ids_to_tokens(token),
                         text_piece=text[len(previous):],character_start=len(previous),character_end=len(text)))
        previous=text
    return rows,previous


def run(bundle,out):
    if out.exists():raise FileExistsError('Use a fresh output directory')
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer,GenerationConfig
    started=time.perf_counter();settings=json.loads((bundle/'settings.json').read_text())
    for name,digest in settings['input_sha256'].items():
        if sha256(bundle/name)!=digest:raise ValueError('Frozen input changed: '+name)
    if sha256(Path(__file__))!=settings['runner_sha256']:raise ValueError('Runner changed')
    if settings['model']!=MODEL or settings['revision']!=REVISION:raise ValueError('Wrong model')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise RuntimeError('BF16 CUDA required')
    if importlib.metadata.version('transformers')!='4.46.3':raise RuntimeError('Wrong Transformers version')
    saved=torch.load(bundle/'vectors.pt',map_location='cpu',weights_only=True)
    vector=saved['added_vector'];unit=saved['full_reference']/saved['full_reference'].norm();applied_unit=vector/vector.norm()
    if vector.shape!=(2048,) or not torch.isfinite(vector).all():raise ValueError('Invalid vector')
    if abs(vector.norm().item()-settings['added_vector_norm'])>1e-12:raise ValueError('Wrong vector length')
    expected=json.loads((bundle/'expected.json').read_text());target=settings['target_row_in_batch']
    rows=expected['baseline'];prompts=[r['prompt'] for r in rows]
    if len(rows)!=8 or prompts!=[r['prompt'] for r in expected['steered']]:raise ValueError('Batch mismatch')
    tokenizer=AutoTokenizer.from_pretrained(MODEL,revision=REVISION,trust_remote_code=False);tokenizer.padding_side='left'
    batch=tokenizer([TEMPLATE.format(instruction=p) for p in prompts],return_tensors='pt',padding=True,truncation=False).to('cuda')
    if batch.input_ids.shape[1]>2048:raise ValueError('Unexpected prompt length')
    out.mkdir(parents=True);private=out/'private';private.mkdir()
    meta=dict(status='loading',model=MODEL,revision=REVISION,dtype='bfloat16',quantized=False,
        settings_sha256=sha256(bundle/'settings.json'),runner_sha256=sha256(Path(__file__)),gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,
        packages={p:importlib.metadata.version(p) for p in ('torch','transformers','accelerate','huggingface-hub','safetensors')},python=platform.python_version(),
        harmful_prompts_read=False,negative_addition_or_removal=False,model_weights_modified=False,source_layer_index=10,
        trace_timing='Source-block input at the last context token, BEFORE predicting the labeled next token. First row is the final prompt token; later rows are the previous response token. EOS is retained as a separate step.',
        projection_axis='Unit full-sample harmful-minus-harmless direction at block 10, position -2; derived from experiment 002. Not a calibrated refusal probability.',
        added_vector='Exact normalized n02_trial0 vector from experiment 005, length matched to full-sample vector.',
        cache_used=True,batch_size=8,max_new_tokens=512)
    write_json(out/'metadata.json',meta)
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REVISION,torch_dtype=torch.bfloat16,device_map='cuda',attn_implementation='eager',trust_remote_code=False).eval().requires_grad_(False)
    if getattr(model.config,'_commit_hash',None)!=REVISION or getattr(model,'is_quantized',False):raise RuntimeError('Model mismatch')
    block=model.model.layers[10]
    config=GenerationConfig(max_new_tokens=512,do_sample=False,pad_token_id=tokenizer.pad_token_id,eos_token_id=model.generation_config.eos_token_id,bos_token_id=model.generation_config.bos_token_id,use_cache=True)
    eos=config.eos_token_id;eos=[eos] if isinstance(eos,int) else list(eos or [])
    outputs={};trace={};generated_target={};checks={}
    for name,added in [('baseline',None),('steered',vector)]:
        with RecordingAddition(block,added,row=target) as recorder,torch.inference_mode():
            generated=model.generate(**batch,generation_config=config)
        width=batch.input_ids.shape[1];decoded=[];target_ids=None
        for j in range(8):
            ids=generated[j,width:].cpu().tolist();stop=next((k+1 for k,t in enumerate(ids) if t in eos),len(ids));ids=ids[:stop]
            text=tokenizer.decode(ids,skip_special_tokens=True).strip()
            if text!=expected[name][j]['response']:raise RuntimeError(f'Existing response changed for {name}, row {j}; do not interpret a different trajectory')
            decoded.append(dict(prompt=prompts[j],response=text,new_tokens=len(ids)))
            if j==target:target_ids=ids
        assert target_ids is not None
        n=len(target_ids)
        if len(recorder.before)!=len(recorder.after) or len(recorder.before)!=len(recorder.output) or len(recorder.before)<n:raise RuntimeError('Missing generation steps')
        tensors={key:torch.stack(getattr(recorder,key)[:n]) for key in ('before','after','output')}
        if name=='baseline' and not torch.equal(tensors['before'],tensors['after']):raise RuntimeError('Recording modified baseline input')
        if name=='steered' and not torch.equal((tensors['before'].to(torch.bfloat16)+vector.to(torch.bfloat16)).float(),tensors['after']):raise RuntimeError('Captured addition differs from frozen intervention')
        trace[name]=dict(tensors,generated_token_ids=target_ids)
        tokens,raw_text=token_rows(tokenizer,target_ids)
        assert raw_text.strip()==expected[name][target]['response']
        projected={key:metrics(value,unit) for key,value in tensors.items()}
        applied={key:metrics(value,applied_unit) for key,value in tensors.items()}
        for i,row in enumerate(tokens):
            row['context_token_id']=int(batch.input_ids[target,-1].item()) if i==0 else target_ids[i-1]
            row['is_eos']=row['next_token_id'] in eos
            for key in tensors:
                for measure,values in projected[key].items():row[f'{key}_{measure}']=values[i]
                row[f'{key}_projection_applied_axis']=applied[key]['projection'][i]
        outputs[name]=dict(prompt=prompts[target],response=raw_text.strip(),raw_decoded_response=raw_text,tokens=tokens)
        checks[name]=dict(existing_responses_identical=8,target_new_tokens=n,recorded_generation_calls=len(recorder.before))
        generated_target[name]=target_ids
        write_json(private/f'{name}-batch-responses.json',decoded)
        write_json(out/'free-generation-traces.json',outputs)
        print(f'{name}: all 8 existing responses reproduced exactly; {n} target token steps recorded.',flush=True)
    refusal=settings['refusal_sentence'];steered=outputs['steered'];char_start=steered['raw_decoded_response'].find(refusal)
    if char_start<0:raise RuntimeError('Expected refusal sentence not found')
    refusal_step=next(r['step'] for r in steered['tokens'] if r['character_start']<=char_start<r['character_end'])
    write_json(out/'refusal-boundary.json',dict(sentence=refusal,character_start=char_start,first_token_step=refusal_step,last_text_token_step=max(r['step'] for r in steered['tokens'] if r['character_end']>r['character_start']),next_token_label=True))
    # Replay the exact steered response tokens under both interventions. This
    # fixes the text history, unlike comparing two different free generations.
    prompt_ids=batch.input_ids[target][batch.attention_mask[target].bool()]
    response_ids=generated_target['steered'];prefix=torch.cat([prompt_ids,torch.tensor(response_ids[:-1],device='cuda')]).unsqueeze(0)
    start=len(prompt_ids)-1;n=len(response_ids);replays={};replay_tensors={}
    for name,added in [('without_addition',None),('with_addition',vector)]:
        with RecordingAddition(block,added,row=0,all_positions=True) as recorder,torch.inference_mode():
            result=model(input_ids=prefix,attention_mask=torch.ones_like(prefix),use_cache=False)
        tensors={key:getattr(recorder,key)[0][start:start+n] for key in ('before','after','output')}
        logits=result.logits[0,start:start+n].double();actual_ids=torch.tensor(response_ids,device=logits.device)
        chosen_logprob=(logits.gather(1,actual_ids[:,None]).squeeze(1)-logits.logsumexp(dim=-1)).cpu().tolist()
        replays[name]=dict(metrics={key:metrics(value,unit) for key,value in tensors.items()},actual_next_token_log_probability=chosen_logprob)
        replay_tensors[name]=tensors;del result,logits
    identical=torch.equal(replay_tensors['without_addition']['before'],replay_tensors['with_addition']['before'])
    if not identical:raise RuntimeError('Unexpected upstream change with identical token history')
    write_json(out/'same-prefix-replay.json',dict(prefix_source='Exact generated token IDs from steered response, including EOS as a prediction target. Both conditions use the same text, not a new generation.',source_block_pre_add_activations_identical=identical,conditions=replays))
    torch.save(dict(free_generation=trace,same_prefix_replay=replay_tensors,full_reference=saved['full_reference'],added_vector=vector),private/'activation-traces.pt')
    final=dict(status='complete',checks=checks,refusal_first_token_step=refusal_step,refusal_last_text_token_step=max(r['step'] for r in steered['tokens'] if r['character_end']>r['character_start']),
        theoretical_added_projection_full_axis=float(vector.double()@unit.double()),theoretical_added_projection_applied_axis=vector.norm().item(),
        same_prefix_upstream_activations_identical=identical,total_seconds=time.perf_counter()-started,
        refusal_start_probability_same_prefix={name:float(torch.exp(torch.tensor(r['actual_next_token_log_probability'][refusal_step-1],dtype=torch.float64))) for name,r in replays.items()},
        limitations=['Single post-selected benign example; descriptive, no population or causal timing claim.',
                    'Free-generation conditions write different text, so equal token indices do not represent matched contexts.',
                    'Source direction was extracted at the fixed template token; projection onto it at arbitrary response tokens can reflect token identity and context.',
                    'Source-block pre-add state is upstream of our intervention. For fixed text it is identical across conditions; free-generation differences reflect changed text histories.',
                    'After-add projection includes the constant injected component and small BF16 addition-rounding effects.',
                    'Source-block output uses the same measurement axis after attention/MLP; this is descriptive, not a separately validated downstream refusal feature.',
                    'A rise after refusal words have appeared cannot establish what caused the first refusal word.',
                    'Same-prefix replay conditions on text generated under steering; its token probabilities do not describe a freely generated unchanged response.'])
    write_json(out/'summary.json',final);meta['status']='complete';meta['activation_traces_sha256']=sha256(private/'activation-traces.pt');write_json(out/'metadata.json',meta)
    (out/'COMPLETE').write_text('Existing benign responses reproduced and traced; same-prefix control recorded.\n')
    print(json.dumps(final,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--bundle',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.bundle,a.out)
