# Saved artifacts

Folders describe the purpose and status of each artifact. Hardware checks are kept separate from experimental runs.

- `test-runs/2026-12-06-gpu-preflight/`: completed benign infrastructure check. `summary.json` is versioned; `raw/` contains the verified local archive, activations, environment, logs, and billing snapshots and is ignored by Git. This is not a replication result.
- `datasets/seed-198-v1/`: frozen pre-model-filtering dataset selection. Versioned manifests, hashed membership, and overlap audit describe the selection. `private/` contains prompt text locally and is ignored by Git.

- `experiments/001-check-refusal-tendency/`: completed unchanged-Gemma refusal check, with verified counts and kept/removed IDs in `run-001/`; full row scores and logs are stored locally under `private/run-001/`.

- `experiments/002-extract-directions/`: completed direction extraction and validation analysis; public numeric summaries in `run-001/`, with full activation caches and direction vectors locally under `private/run-001/`.

- `experiments/003-benign-steering/`: completed benign-only candidate selection and held-out positive-addition evaluation; figures, phrase counts, and limitations are under `run-001/`, and full response archives are local under `private/run-001/`.

- `experiments/004-sample-size/`: completed local direction-stability extension using cached training activations, with trial measurements and figures in `run-001/`. No GPU or new model responses were used.

- `experiments/005-sample-size-steering/`: completed equal-length positive-addition evaluation of 12 predetermined smaller-sample directions on the same 100 benign prompts, with 16 prior-control consistency responses. Public results and figures are in `run-001/`; exact responses and vectors are local under `private/`. A complete assistant review of the 65 phrase-negative responses is recorded under `run-001/nonmatching-review/`, separately from the original phrase counts.

- `experiments/006-spooky-house-token-trace/`: completed descriptive token trace of one selected benign example, reproducing 16 saved responses and recording a same-text replay control. Numeric traces and figures are in `run-001/`; exact activations and archives are local under `private/`. The stopped first attempt is documented separately under `attempts/attempt-001/`.

- `experiments/007-strength-sweep/`: completed positive-addition strength comparison at 0, 0.25, 0.5, 0.75, and 1 using the fixed full-sample direction and 100 benign prompts. New responses at the three intermediate strengths and 16 endpoint consistency responses were generated; endpoints are reused from experiment 003. Counts, paired prompt outcomes, inspection notes, and the curve are under `run-001/`.

The controlled benign reproduction is complete through held-out benign steering evaluation, followed by the local sample-size analysis and equal-length benign steering extension. Harmful-response generation, refusal-removal experiments, and the topic-dependence extension have not been run. Future experiments should get separately named run folders recording their configuration and dataset manifest hashes.

Credential files remain outside artifacts in the ignored `.env` and `.secrets/` locations. Author reference data and code live in the ignored `reference/` directory at a pinned upstream revision.
