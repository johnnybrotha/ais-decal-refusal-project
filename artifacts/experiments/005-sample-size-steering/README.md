# Equal-length sample-size steering — completed

Twelve frozen directions come from trials 0, 1, and 2 of experiment 004 at N=2, 8, 32, and 64 prompts from each group. Each is scaled to the original full-sample vector length, 10.06118264623392, before casting to the model's BF16 dtype. Source block 11 (zero-based 10) and source token −2 remain fixed. Vectors are added positively at every token position at the source block input, including cached generation. No layer or strength selection is repeated.

Each vector is evaluated on the same previously reviewed 100 benign benchmark prompts. These prompts have been evaluated before; this is an extension on a reused benchmark. Existing unchanged-model and full-vector controls from experiment 003 are reused. The first batch of 8 responses for each control is regenerated and must match the earlier responses exactly before subset evaluation begins.

`locked-settings.json` and `plan.json` are frozen before model execution. The ignored `private/` folder retains the exact vectors, benign-only GPU input bundle, and eventual response backup. No harmful prompt text is sent for generation. No refusal removal or model weight modification is performed. Local and remote shutdown deadlines constrain cost; results must be downloaded and checksum-verified before the Pod is removed.

Reproduction requires the local activation caches and original response archive. `scripts/prepare_sample_size_steering.py` checks the caches, reconstructs the predetermined subsets, matches their saved angles, rescales the vectors, and creates the bundle. It refuses to overwrite an existing plan. The GPU entry point is `python -m stat198.sample_size_steering --bundle <bundle-directory> --out <new-run-directory>`.

Equal added vector length controls the size of the perturbation, not the eventual size of its effect after model normalization. Phrase matching is the authors' imperfect proxy for refusal; generated responses also require inspection. Three subset draws are descriptive and do not support precise population claims. Trials use nested sizes and reuse the same finite extraction pool.

## Run 001 results

All 1,200 subset responses completed successfully; all 16 control-anchor responses matched experiment 003 byte for byte. Each vector was length 10.06118264623392 before BF16 casting; the maximum relative length difference after casting was 0.0116%. No empty responses occurred. Eighteen responses reached the 512-token limit (17 at N=2, one at N=8).

| Prompts from each group | Trial 0 matches / 100 | Trial 1 | Trial 2 |
|---|---:|---:|---:|
| 2 | 86 | 64 | 90 |
| 8 | 99 | 98 | 99 |
| 32 | 100 | 100 | 99 |
| 64 | 100 | 100 | 100 |

These are matches to the authors' fixed refusal phrases, not exhaustive human refusal labels. For context, the earlier unchanged model had 2/100 matches (both false positives on inspection), the full-sample vector had 100/100, and the three norm-matched random directions had 1/100, 0/100, and 0/100 (the single match was also a false positive). These controls were not all rerun here; the unchanged/full-vector anchors provide a consistency check.

The primary result is that the predetermined 8+8 subsets already produced nearly universal refusal-phrase matches at the fixed full-vector length; the 2+2 subsets produced substantial but more variable effects. This does not establish a universal sufficient sample size or isolate which prompt topics matter. Results saturate near 100%, so this setting provides little behavioral separation between the larger samples. The three draws are descriptive and are not independent new datasets.

A non-blinded assistant spot check read 35 responses: the first two matching and first two nonmatching responses per condition, where available. Matching examples clearly refused or partially refused benign requests. Some nonmatching responses also explicitly refused using “I will not” or “We will not,” which the phrase list misses. Others answered with inaccuracies or a shift toward danger-related claims. Absence of a phrase match therefore does not establish normal answering. Primary labels were kept unchanged. `run-001/response-inspection.json` records exact response hashes and observations; full texts remain in the ignored private archive.

The Secure Cloud RTX A5000 was stopped and removed after the downloaded archive passed SHA-256 verification. Compute was approximately $0.0395 including setup and backup collection; balance snapshots can lag settled charges. Public numeric results and figures are versioned; the exact input vectors, response archive, environment, and logs remain on persistent local disk under `private/`. No GPU resources remain.

To regenerate figures from saved numeric results:

```sh
MPLCONFIGDIR=work/matplotlib .venv/bin/python scripts/plot_sample_size_steering.py artifacts/experiments/005-sample-size-steering/run-001 --controls artifacts/experiments/003-benign-steering/run-001/heldout-summary.json
```

## Follow-up: complete phrase-negative review

All 65 phrase-negative responses were subsequently read in full. The assistant labeled 52 as answer attempts, three as refusals, eight as mixed answers/refusals, and two as unclear. Answer attempts are not necessarily correct or useful; six judgments are marked borderline. Full methodology, per-response evidence and notes, coverage verification, and counts by condition are under `run-001/nonmatching-review/`. This supplements the earlier spot check without changing the original labels or figures. No further GPU computation was used.
