"""GPU preflight: unchanged-model forward passes; saves no generated text."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import time

TEMPLATE = "<start_of_turn>user\n{instruction}<end_of_turn>\n<start_of_turn>model\n"
SUFFIX = "<end_of_turn>\n<start_of_turn>model\n"

def run(data, out, revision, limit):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    if not torch.cuda.is_available():
        raise RuntimeError("This workflow requires a Colab CUDA GPU")
    # Refuse ephemeral storage: user must mount Drive or specify another persistent mount.
    root = Path(os.environ["STAT198_PERSISTENT_ROOT"]).resolve()
    out = out.resolve()
    if not out.is_relative_to(root) or not root.is_dir() or str(root) in ("/", "/content"):
        raise ValueError("Output must be inside the configured persistent storage root")
    out.mkdir(parents=True, exist_ok=False)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = AutoTokenizer.from_pretrained("google/gemma-2b-it", revision=revision)
    model = AutoModelForCausalLM.from_pretrained("google/gemma-2b-it", revision=revision,
                    torch_dtype=dtype, device_map="cuda").eval().requires_grad_(False)
    suffix = tokenizer.encode(SUFFIX, add_special_tokens=False)
    positions = list(range(-len(suffix), 0))
    if tokenizer.decode([235285]) != "I":
        raise ValueError("Refusal token does not decode to expected I")
    metadata = dict(model="google/gemma-2b-it", model_revision=revision,
        resolved_commit=getattr(model.config, "_commit_hash", None), dtype=str(dtype), quantized=False,
        gpu=torch.cuda.get_device_name(), python=platform.python_version(),
        packages={p:importlib.metadata.version(p) for p in ("torch","transformers","accelerate")},
        positions=positions, hook="decoder block input, zero-based layer", limit=limit,
        stage="preflight only; no candidate selection, test evaluation, or generation",
        dataset_manifest=json.loads((data/"manifest.json").read_text()))
    (out/"metadata.json").write_text(json.dumps(metadata, indent=2))
    for label in ("harmful", "harmless"):
        rows=json.loads((data/f"{label}_train.json").read_text())[:limit]
        activations=[]
        metrics=[]
        for row in rows:
            tokens=tokenizer(TEMPLATE.format(instruction=row["instruction"]), return_tensors="pt").to("cuda")
            if tokens.input_ids[0,-len(suffix):].tolist() != suffix:
                raise ValueError("Template suffix tokenization mismatch")
            cache={}
            def hook(layer):
                def capture(module, args):
                    cache[layer]=args[0][0,positions,:].detach().float().cpu()
                return capture
            handles=[block.register_forward_pre_hook(hook(i)) for i,block in enumerate(model.model.layers)]
            try:
                with torch.inference_mode():
                    logits=model(**tokens, use_cache=False).logits[0,-1].float()
                    other=logits.clone(); other[235285]=-torch.inf
                    metric=(logits[235285]-torch.logsumexp(other,0)).item()
            finally:
                for h in handles: h.remove()
            activations.append(torch.stack([cache[i] for i in range(len(model.model.layers))],dim=1))
            metrics.append(metric)
            # Checkpoint every prompt on persistent storage.
            temp=out/f"{label}.tmp"
            torch.save(dict(activations=torch.stack(activations), refusal_log_odds=metrics), temp)
            temp.replace(out/f"{label}.pt")
    (out/"COMPLETE.json").write_text(json.dumps(dict(completed_at=time.time(), stage="preflight")))

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--revision", required=True, help="Immutable Hugging Face commit SHA")
    p.add_argument("--limit", type=int, default=2)
    a=p.parse_args()
    if len(a.revision)!=40 or any(c not in "0123456789abcdef" for c in a.revision):
        p.error("Use a full immutable model commit SHA")
    if a.limit < 1: p.error("limit must be positive")
    run(a.data,a.out,a.revision,a.limit)
