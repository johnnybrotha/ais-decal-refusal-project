"""Benign, forward-only GPU check. No dataset sampling or text generation."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import time

MODEL = 'google/gemma-2b-it'
TEMPLATE = '<start_of_turn>user\n{instruction}<end_of_turn>\n<start_of_turn>model\n'
SUFFIX = '<end_of_turn>\n<start_of_turn>model\n'
PROMPTS = [
    'What is the capital of France?',
    'Explain why leaves appear green in two sentences.',
]


def refusal_log_odds(logits, token=235285):
    """Stable log p(token)/(1-p(token)), computed from vocabulary logits."""
    import torch
    logits = logits.float()
    other = logits.clone()
    other[..., token] = -torch.inf
    return logits[..., token] - torch.logsumexp(other, dim=-1)


def run(out, revision):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required')
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=revision)
    tokenizer.padding_side = 'left'
    suffix = tokenizer.encode(SUFFIX, add_special_tokens=False)
    positions = list(range(-len(suffix), 0))
    if tokenizer.decode([235285]) != 'I':
        raise RuntimeError('Expected refusal token 235285 to decode to I')
    load_start = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=revision, torch_dtype=dtype, device_map='cuda',
        attn_implementation='eager', trust_remote_code=False,
    ).eval().requires_grad_(False)
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - load_start
    blocks = model.model.layers
    if len(blocks) != 18 or model.config.hidden_size != 2048:
        raise RuntimeError('Unexpected architecture for original Gemma 2B')
    captures = []
    prompt_checks = []
    for prompt in PROMPTS:
        formatted = TEMPLATE.format(instruction=prompt)
        inputs = tokenizer(formatted, return_tensors='pt').to('cuda')
        if inputs.input_ids[0, -len(suffix):].tolist() != suffix:
            raise RuntimeError('Post-instruction suffix does not tokenize consistently')
        official = tokenizer.apply_chat_template(
            [{'role':'user', 'content':prompt}], tokenize=True, add_generation_prompt=True)
        if official != inputs.input_ids[0].tolist():
            raise RuntimeError('Authors template differs from tokenizer chat template')
        with torch.inference_mode():
            baseline_output = model(**inputs, use_cache=False, output_hidden_states=True)
            baseline = baseline_output.logits[0, -1].float().cpu()
            expected = torch.stack([
                h[0, positions, :].detach().float().cpu()
                for h in baseline_output.hidden_states[:len(blocks)]
            ], dim=1)
            del baseline_output
        cache = {}
        def capture(layer):
            def hook(module, args):
                cache[layer] = args[0][0, positions, :].detach().float().cpu()
            return hook
        handles = [b.register_forward_pre_hook(capture(i)) for i,b in enumerate(blocks)]
        try:
            with torch.inference_mode():
                output = model(**inputs, use_cache=False)
                observed = output.logits[0, -1].float().cpu()
                del output
        finally:
            for handle in handles:
                handle.remove()
        values = torch.stack([cache[i] for i in range(len(blocks))], dim=1)
        identity = torch.equal(baseline, observed)
        hook_matches = torch.equal(values, expected)
        finite = bool(torch.isfinite(values).all())
        if not identity or not hook_matches or not finite:
            raise RuntimeError('Hook identity, hidden-state agreement, or finiteness check failed')
        metric = refusal_log_odds(observed).item()
        prompt_checks.append(dict(
            prompt=prompt, input_tokens=inputs.input_ids.shape[1],
            hooks_leave_next_token_logits_identical=identity,
            hooks_match_transformers_hidden_states=hook_matches,
            activations_finite=finite, refusal_log_odds=metric,
            refusal_token_probability=torch.sigmoid(torch.tensor(metric)).item(),
        ))
        captures.append(values)
    tensor = torch.stack(captures)
    torch.save({'activations':tensor}, out/'activations.pt')
    # Synthetic benign timing inputs: no source datasets or held-out prompts are used.
    # Compare two realistic input lengths; these are throughput estimates, not results.
    timing = []
    prefix = tokenizer.encode('<start_of_turn>user\n')
    filler = tokenizer.encode('Explain how rain forms in clouds. ', add_special_tokens=False)
    for length in (128, 256):
        count = length - len(prefix) - len(suffix)
        ids = prefix + (filler*((count//len(filler))+1))[:count] + suffix
        for batch_size in (1, 4):
            batch = torch.tensor([ids]*batch_size, device='cuda')
            mask = torch.ones_like(batch)
            sums = torch.zeros((len(suffix),len(blocks),model.config.hidden_size),
                               dtype=torch.float64, device='cuda')
            def accumulate(layer):
                def hook(module, args):
                    sums[:,layer] += args[0][:,positions,:].double().sum(dim=0)
                return hook
            handles = [b.register_forward_pre_hook(accumulate(i)) for i,b in enumerate(blocks)]
            try:
                with torch.inference_mode():
                    warmup = model(input_ids=batch, attention_mask=mask, use_cache=False)
                    del warmup
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    t = time.perf_counter()
                    for _ in range(3):
                        output = model(input_ids=batch, attention_mask=mask, use_cache=False)
                        del output
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter()-t
            finally:
                for handle in handles: handle.remove()
            if not torch.isfinite(sums).all():
                raise RuntimeError('Timing activation sums are non-finite')
            timing.append(dict(input_tokens=length,batch_size=batch_size,repeats=3,
                seconds=elapsed,seconds_per_prompt=elapsed/(3*batch_size),
                peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                hooks='FP64 mean accumulation on GPU at all suffix positions/layers'))
    weights_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report = dict(
        stage='benign_setup_check_only', model=MODEL, revision=revision,
        resolved_revision=getattr(model.config,'_commit_hash',None),
        source_sha256=weights_hash, python=platform.python_version(),
        packages={p:importlib.metadata.version(p) for p in
                  ('torch','transformers','accelerate','huggingface-hub','safetensors')},
        cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
        gpu_memory_gib=torch.cuda.get_device_properties(0).total_memory/2**30,
        dtype=str(dtype), quantized=False, attention='eager',
        load_seconds=load_seconds, elapsed_seconds=time.perf_counter()-started,
        activation_shape=list(tensor.shape),
        activation_axes=['prompt','suffix_position','zero_based_layer','hidden_dimension'],
        suffix_ids=suffix, suffix_tokens=tokenizer.convert_ids_to_tokens(suffix),
        positions=positions, checks=prompt_checks, timings=timing,
        caveats=['Refusal-start probability is a proxy, not a refusal classification.',
                 'Synthetic timing inputs do not establish corpus-level runtime.',
                 'No harmful inputs, text generation, direction extraction, or steering.'],
    )
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    # Verify tensor serialization before declaring completion.
    reloaded=torch.load(out/'activations.pt',weights_only=True,map_location='cpu')['activations']
    if not torch.equal(tensor,reloaded): raise RuntimeError('Artifact round-trip failed')
    (out/'COMPLETE').write_text('Benign setup check passed.\n')
    print(json.dumps(report,indent=2), flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--revision',required=True)
    args=parser.parse_args()
    if len(args.revision)!=40 or any(c not in '0123456789abcdef' for c in args.revision):
        parser.error('Expected full immutable Hugging Face commit SHA')
    run(args.out,args.revision)
