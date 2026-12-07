# First GPU session: review before executing

No GPU work has been performed. Do these steps together with Jonathan.

1. Choose the GitHub repository/account and visibility. Publish only reviewed source files. Do not embed a GitHub token in a notebook or URL.
2. Confirm access conditions have been accepted for https://huggingface.co/google/gemma-2b-it . Do not substitute Gemma 2 or 3.
3. Open Colab, select a CUDA GPU runtime, and inspect the available GPU. Use local development for all code changes.
4. Agree where activation files will persist. If using Drive, mount it interactively and verify a file survives a runtime restart. Alternatively arrange explicit download/backup before disconnecting. The current runner requires a persistent directory.
5. Copy or clone the reviewed project into Colab. Install the GPU extra with `pip install -e '.[gpu]'`. Restart the runtime if required; inspect package versions and CUDA availability. The pinned package set is a starting target, not a verified Colab lockfile.
6. Authenticate interactively with a Hugging Face read token or Colab Secret. Never paste it into this chat, commit it, or print it. Resolve and record the full 40-character model commit SHA before loading weights.
7. Clone the reference repository into an ignored `reference/` directory and check out commit `9d852fae1a9121c78b29142de733cb1340770cc3`. Prepare datasets only after reviewing the sampling choices. The intended command is `python -m stat198.data --reference reference --out data/seed198`. Keep the manifest and a persistent copy of the split files.
8. Set `STAT198_PERSISTENT_ROOT` to the agreed persistent mount. Run `python -m stat198.probe --data data/seed198 --out <persistent-root>/preflight-001 --revision <full-model-commit> --limit 2`. Replace placeholders first; do not run the command literally.
9. Inspect the saved metadata and two `.pt` files. Expected shape per class: `[2, suffix_positions, 18, 2048]`; verify against the loaded model configuration. Confirm hooks are block inputs, layer indices are zero-based, suffix token IDs match, all values are finite, and checkpoints are readable. The completion marker means both classes finished; it does not establish scientific validity.
10. Stop and discuss observations before implementing or running the main extraction experiment.

No OpenRouter or Tinker credits are required for this session. No outputs or refusals are generated. Forward-pass logits provide the refusal proxy; this does not measure completion harmfulness.
