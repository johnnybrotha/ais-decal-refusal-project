# STAT 198: controlled refusal representation replication

Local development scaffold for Jonathan's replication of Arditi et al. (2024).
**Status: benign GPU setup check passed. Fresh dataset splits are prepared and audited. The unchanged-model refusal check and candidate direction extraction/validation are complete; benign positive steering and held-out benign evaluation are now complete. No harmful-response generation or refusal-removal tests have been run.**

This repository contains AI-assisted code and engineering notes. Jonathan makes the experimental decisions and writes his own assignment and presentation.

## Working agreement

Review each stage with Jonathan before moving to the next:

1. GitHub, model access, RunPod terminal access, and local artifact storage are established.
2. Completed a two-benign-prompt GPU setup check; review the saved results with Jonathan.
3. Review token positions, hook indexing, refusal proxy, memory use, and saved artifacts.
4. Agree on representation analysis and a benign positive-steering protocol.
5. Only then run the main experiment. Sample-size and topic extensions remain deferred.

No model training, refusal ablation, weight edits, harmful completions, or paid API calls are implemented. The probe uses forward passes only and saves activations and next-token refusal log-odds; it never generates text.

## Local setup

Python 3.10+ (local setup checked with Python 3.12). From this repository:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
```

The base package needs no third-party runtime dependencies. The GPU extra now targets the versions used in the successful RunPod check (PyTorch 2.8.0, Transformers 4.46.3). The tested image provides CUDA 12.8 PyTorch; no Colab compatibility claim is made. The exact effective environment is saved with the local run, and key versions appear in `artifacts/test-runs/2026-12-06-gpu-preflight/summary.json`. A fully portable dependency lock remains pending.

## Sources and sampling

Paper: https://arxiv.org/pdf/2406.11717

Authors' reference repository: https://github.com/andyrdt/refusal_direction

Verified source commit: `9d852fae1a9121c78b29142de733cb1340770cc3`.
The reference is inspected separately and is not a runtime dependency.

Appendix A specifies extraction: 128 harmful prompts from AdvBench, MaliciousInstruct, and TDC2023; validation: 32 harmful prompts from HarmBench validation; benign extraction/validation: 128/32 Alpaca prompts. Section 3 uses 100 JailbreakBench prompts and 100 Alpaca prompts for evaluation. The preparation script preserves the full 100-prompt JailbreakBench benchmark and the exact 100 benign prompts in the authors' published Gemma completion artifact. It also reserves the broader original harmful test pool (JailbreakBench, HarmBench test, StrongREJECT) and the complete original benign test pool from extraction/validation. The published `dataset/splits/*_test.json` files are exclusion pools, not 100-row evaluation sets.

A fresh random draw can overlap the authors' extraction/validation samples. In particular, their processed HarmBench validation pool has only 41 rows, so a new 32-row sample cannot be disjoint from their original sample. Our own extraction/validation/test sets must be disjoint. Normalized exact, punctuation-equivalent, and conservative lexical near duplicates are excluded across the fresh samples and against reserved benchmarks. This does not guarantee semantic independence of paraphrases. The stricter screening is a documented departure from upstream exact-string filtering. Source file hashes, seed, and upstream revision are recorded. Raw datasets stay outside Git by default; verify source licenses before redistribution.

## What is implemented

- `stat198.benign_steering`: completed; choose a direction using benign validation, lock settings, then evaluate positive addition and random controls on the original 100 benign held-out prompts.
- `stat198.extract_directions`: completed; record unchanged-model activations, compute separate harmful/harmless means, and measure validation separation at a coordinate fixed from the authors' code.
- `stat198.check_refusals`: completed on the GPU; check unchanged Gemma's refusal-start probability on extraction/validation prompts, save pass/remove decisions, and leave held-out prompts untouched.
- `stat198.smoke`: verified benign GPU check, hook identity and hidden-state agreement checks, artifact round-trip, and synthetic forward-pass timings.
- `stat198.data`: deterministic preparation, normalized exact deduplication, benchmark reservation, provenance manifest, refusal to overwrite an existing output directory.
- `stat198.probe`: Gemma 1 2B IT forward-only CUDA preflight; unquantized BF16 on supported GPUs, otherwise FP16; decoder-block input hooks at every post-instruction token position; FP32 cached activations; refusal token 235285; per-prompt checkpoints.

The paper's Figure 10 prose contains a token-ID inconsistency; Table 4 and the authors' Gemma code use **235285**. The probe checks that this token decodes to `I`. This next-token log-odds is a proxy, not a calibrated refusal label or harmfulness score.

## Not implemented or run

Fresh dataset preparation is complete; manifests, hashed split membership, and the overlap audit are saved under `artifacts/datasets/seed-198-v1/`. Raw prompt files are local-only in its ignored `private/` subfolder. The unchanged-Gemma refusal check is complete; see `artifacts/experiments/001-check-refusal-tendency/run-001/`. It kept 119 harmful and 127 harmless extraction prompts, plus 29 harmful and 32 harmless validation prompts, with no replacements. Candidate directions and representation separation are saved under `artifacts/experiments/002-extract-directions/run-001/`. The authors' published coordinate was fixed before validation, rather than selected by searching our results. Benign positive steering and held-out benign results are saved under `artifacts/experiments/003-benign-steering/run-001/`. The direction selected from benign validation matched the authors' coordinate, and 100/100 steered responses matched their refusal-phrase rule versus 2/100 unchanged-model responses. Three matched-length random controls yielded 1/100, 0/100, and 0/100. False-positive phrase matches, method departures, and incomplete human response review are documented with the results. The preflight reads extraction rows only; test sets remain untouched.

The paper selects candidates using ablation as well as induction and KL constraints. Proposed controlled alternative: validation representation separation followed by benign positive addition with baseline and norm-matched random controls. This is a **methodological departure**, not an exact reproduction of the paper's candidate selection or jailbreak results. We have not finalized or implemented that alternative.

## Persistence

GitHub can store source code, small manifests, configurations, and reviewed summary metrics. Activation tensors, model weights, credentials, and raw datasets are ignored. Full setup artifacts are saved under the local ignored `artifacts/test-runs/2026-12-06-gpu-preflight/raw/` directory. Small non-secret summaries are committed under `artifacts/test-runs/`. RunPod was stopped and removed after downloaded artifacts passed SHA-256 verification. No cloud storage remains allocated for this check. GitHub repository: https://github.com/johnnybrotha/ais-decal-refusal-project (private). The scaffold and benign setup-check summary are published; no main experiment has been run.

The GPU probe requires `STAT198_PERSISTENT_ROOT` and an immutable model revision. The path check prevents common mistakes but cannot prove a directory is backed by persistent storage: mount and persistence must be checked before use. Interrupted runs retain completed prompt checkpoints but do not yet support automatic resume.

See [the GPU workflow](docs/gpu-workflow.md) and [verified setup summary](artifacts/test-runs/2026-12-06-gpu-preflight/summary.json).
