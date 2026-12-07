# Saved artifacts

Folders describe the purpose and status of each artifact. Hardware checks are kept separate from experimental runs.

- `test-runs/2026-12-06-gpu-preflight/`: completed benign infrastructure check. `summary.json` is versioned; `raw/` contains the verified local archive, activations, environment, logs, and billing snapshots and is ignored by Git. This is not a replication result.
- `datasets/seed-198-v1/`: frozen pre-model-filtering dataset selection. Versioned manifests, hashed membership, and overlap audit describe the selection. `private/` contains prompt text locally and is ignored by Git.

- `experiments/001-check-refusal-tendency/`: prepared-only code, verified input hashes, and plan for checking unchanged Gemma's refusal-start probabilities. No model scores have been measured for these prompts.

No main experiment has been run. Future experiments should get separately named run folders recording their configuration and dataset manifest hashes.

Credential files remain outside artifacts in the ignored `.env` and `.secrets/` locations. Author reference data and code live in the ignored `reference/` directory at a pinned upstream revision.
