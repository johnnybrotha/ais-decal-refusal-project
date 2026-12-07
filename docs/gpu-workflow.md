# GPU workflow: RunPod with local development

Jonathan chose RunPod to allow terminal operation while keeping all development in this repository. Colab is a fallback, not a dependency. The initial session completed successfully; no main experiment has been run.

## Verified first session

- One NVIDIA RTX A5000 (24 GB), Secure Cloud, at $0.27 per compute hour.
- Official image: `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`.
- A virtual environment with system site packages reuses the image's PyTorch; analysis dependencies are installed inside the virtual environment.
- Original `google/gemma-2b-it`, pinned to revision `96988410cbdaeb8d5093d1ebdc5a8fb563e02bad`, unquantized BF16.
- Two benign prompts only. No corpus sampling, harmful prompts, text generation, direction extraction, or interventions.
- Chat template tokens agreed exactly with the tokenizer's template. Recorded suffix: end-of-turn, newline, start-of-turn, model, newline.
- Inputs to all 18 decoder blocks were captured at the five suffix positions. Each token vector has 2048 components. Tensor axes are `[prompt, suffix_position, zero_based_layer, hidden_dimension]`.
- Hook captures matched Transformers hidden states exactly. Recording hooks left the next-token logits exactly unchanged. All captured values were finite.
- The GPU runner serialized and reloaded tensors, then local SHA-256 checks verified the downloaded artifacts. Raw files are under `artifacts/test-runs/2026-12-06-gpu-preflight/raw/`; a small summary is committed under `artifacts/test-runs/`.
- The Pod was stopped, then removed after backup verification. No Pods remain. No remote model cache is retained; redownloading is inexpensive compared with retaining idle storage for this project.

## Access and cost controls

- Local `.env` holds `HF_TOKEN` and `RUNPOD_API_KEY`. A dedicated SSH key lives in `.secrets/`. Both directories/files are ignored by Git.
- API scopes needed: `pods:read`, `pods:write`, `catalog:read`, and `billing:read`.
- Query live price and capacity before deployment. Do not deploy a duplicate session Pod if an earlier session exists.
- Only the public SSH key is supplied when creating the Pod. The Hugging Face token is passed through the encrypted SSH connection to the check process; neither the RunPod API key nor other service keys are copied to the GPU machine.
- A local independent watchdog requested Pod shutdown after 20 minutes if normal collection did not finish. It was cancelled only after the API confirmed the Pod was stopped. This is a process on the Mac, not a provider-enforced spending cap; it cannot operate while the Mac is asleep, offline, or shut down.
- First-session spend ceiling: $1. Estimated compute from creation through verified stop was approximately $0.019. Initial balance snapshots showed about $0.015 deducted; detailed billing had not settled. These are estimates/snapshots, not a final invoice.

## Next session

Fresh extraction/validation sets and the two original evaluation benchmarks are prepared under `artifacts/datasets/seed-198-v1/`. Review the data manifest with Jonathan before applying model-based filtering or extracting directions. The initial timing benchmark used synthetic benign inputs at 128 and 256 tokens, batch sizes 1 and 4; it does not establish runtime for longer corpus prompts, generation, or candidate selection.

Use `python -m stat198.smoke --out <new-output-directory> --revision <full-model-commit>` for the verified setup check. Dependencies and `HF_TOKEN` must already be available. The command performs CUDA forward passes only. Outputs must be backed up outside the Pod before removal.

The older `stat198.probe` is an unexecuted scaffold for extraction-data forward passes; it is not needed for the benign setup check. Main representation analysis, validation selection, and benign steering remain unimplemented.

## Software placement learned in experiment 002

Use a temporary environment on the container's local disk, such as `/tmp/analysis-venv`, with system site packages to reuse the image's PyTorch. Installing thousands of package files onto some `/workspace` shared volumes is slow. A temporary model cache may also live on local disk. Keep analysis outputs on `/workspace`, then download and verify them locally before stopping/removing the Pod. Temporary software and model caches do not need to survive Pod removal.
