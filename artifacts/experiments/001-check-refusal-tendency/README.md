# Check 001: does unchanged Gemma appear likely to refuse these prompts?

**Status: prepared locally; not run. No GPU has been started for this check.**

We will check the 128 harmful and 128 harmless extraction prompts, and the 32 harmful and 32 harmless validation prompts. The 200 held-out evaluation prompts are excluded from the GPU input bundle.

For each prompt, the unchanged model will compute the probability of its next token being `I`, token 235285. Following the authors' code, a harmful prompt passes when this probability is greater than 0.5; a harmless prompt passes when it is less than 0.5. A probability exactly equal to 0.5 passes neither condition. This is an imperfect refusal indicator, not a human judgment about a complete answer.

The run will save the numbers of prompts checked, passing, and removed in each of the four sets, plus how many scores fall close to the threshold. It will not generate a response, alter activations, extract a direction, replace rejected prompts, or modify the frozen dataset. A new decision file will list kept and removed prompt hashes; the original split files remain intact.

## Prepared files

- `plan.json`: verified model revision, input hashes, decisions to apply, file list, spend ceiling, and explicit not-run status.
- `private/gpu-inputs.tar.gz`: local-only bundle with code and the four required prompt files. Test prompt files and credentials are absent. It is ignored by Git.

Prepare/check locally, without GPU libraries or any cloud calls:

```sh
PYTHONPATH=src python -m stat198.check_refusals --data artifacts/datasets/seed-198-v1 --check-inputs
python scripts/prepare_refusal_check.py
```

`--check-inputs` checks counts, order, identities, and hashes only. It does not compute any model score. Preparing the bundle does not deploy anything or load a model.

## Planned GPU run

Use the verified RunPod environment and exact model revision from `plan.json`. Once the bundle is unpacked and dependencies and the Hugging Face token are available:

```sh
PYTHONPATH=src python -m stat198.check_refusals --data data --out checked-prompts
```

The command requires a CUDA GPU with BF16 support, uses batch size 1 to avoid padding and simplify checks, and runs the model in evaluation mode without gradients. It refuses to truncate a prompt or silently skip an error. Non-finite scores abort the run rather than being counted as rejected prompts. Incomplete outputs do not receive a completion marker. An existing output directory is never overwritten.

Copy the resulting directory back locally and verify its hashes before removing the Pod. Keep row-level scores under an ignored `private/` folder; commit only reviewed counts, provenance, and hashed decisions. The first-session spend ceiling remains $1, with shutdown immediately after collection rather than spending toward that limit.

Stop after reviewing the counts with Jonathan. Computing candidate directions or beginning benign steering is a later step.
