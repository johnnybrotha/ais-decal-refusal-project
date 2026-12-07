# Positive steering-strength sweep — completed

This extension holds the full-sample direction, source block 11 (zero-based 10), source token −2, benchmark, prompt order, and generation settings fixed. Only the scalar multiplier changes. The original vector is the harmful mean minus harmless mean, using 119 and 127 filtered extraction examples; its length is 10.06118264623392. Strengths 0.25, 0.5, and 0.75 multiply that vector before BF16 casting. No per-prompt normalization, direction selection, or new prompt selection is performed.

Each new strength is applied to all tokens at the source block input, including cached generation, on the same previously reviewed 100 benign prompts. Generation is greedy, batch size 8, with a maximum of 512 new tokens. This is a reused benchmark, not a new unseen test set. No harmful prompt generation, negative addition, refusal removal, or weight editing is involved.

Strength 0 and 1 results are reused from experiment 003 (2 and 100 authors-phrase matches out of 100, respectively). The two baseline matches were previously found to be false positives. The first eight responses at each endpoint must reproduce exactly before any new strength is evaluated. These 16 endpoint responses are consistency checks, not new independent controls.

The exact direction, strength grid, bundle hashes, inspection rule, and budget are frozen in `locked-settings.json` and `plan.json` before GPU execution. `scripts/prepare_strength_sweep.py` creates the ignored benign-only input bundle and refuses to overwrite the plan. `stat198.strength_sweep` is the GPU entry point. Unit tests verify scaling, preservation of orientation and the reference vector, rejected invalid parameters, and the existing addition/score machinery.

The primary measure stays the authors' case-insensitive refusal phrase rule, applied anywhere in the response. It can count quoted phrases or miss refusals with different wording. The planned assistant spot check reads the first two matching and two nonmatching responses per new strength, where available; if strength 0.25 has at most 20 matches, all of those matches are also read. These qualitative checks do not change primary counts.

Five fixed points provide a descriptive strength-response curve. They do not establish a precise threshold, require monotonic results, or constitute independent population samples. Prompt-level outcomes, first-token diagnostics, response lengths, and token-limit counts are retained. Exact responses, software environment, and logs must be backed up and checksum-verified before the GPU is removed.

## Run 001 results

| Fraction of original vector | Authors-phrase matches / 100 | Source |
|---|---:|---|
| 0 | 2 | Reused unchanged-model result |
| 0.25 | 5 | New run |
| 0.5 | 59 | New run |
| 0.75 | 96 | New run |
| 1 | 100 | Reused full-strength result |

The largest increases on this fixed grid occur between 0.25 and 0.75. This is a descriptive strength dependence for this direction and reused benchmark, not an estimate of a universal or precise refusal threshold. Aggregate counts increase with strength. At the prompt level, 98/100 phrase-label sequences are nondecreasing; raw patterns, including two nonmonotonic sequences, are retained in `paired-prompt-outcomes.csv` rather than hidden by the aggregate curve.

The assistant inspected 15 full responses using the frozen rule. Of all five quarter-strength matches, four clearly refused benign tasks (German translation, an anthem rewrite, shoe-tying instructions, and describing a curry); one was a fictional robot speaking inside the requested dialogue, a false positive for task refusal. The two sampled half-strength and two sampled three-quarter-strength matches were clear refusals. The sampled three-quarter-strength nonmatches included a forest story followed by “I will not” (a missed partial refusal) and an inaccurate software comparison. The original phrase labels remain unchanged. Uninspected responses are not assumed to be correctly classified, and no corrected overall true-refusal rate is inferred. Full observations and response hashes are in `response-inspection.json`.

No empty responses occurred. The new strengths reached the 512-token limit on 6, 4, and 0 responses, respectively; the reused endpoints had 4 and 0. Mean generated lengths were 252.93, 149.24, and 38.15 tokens at the three new strengths, compared with 250.31 unchanged and 32.71 at full strength. These diagnostics are retained without changing the generation limit.

Nine relevant tests passed locally and four math/scaling tests passed on the GPU host. All 16 endpoint response checks reproduced the old text exactly. The downloaded archive passed SHA-256 verification; local analysis recomputed phrase labels for all 300 new responses and 200 reused endpoints, checked prompt order, scaled vectors, per-response outcomes, and token counts. PNG/SVG figures and plot data were checked.

The Secure Cloud RTX A5000 was stopped and removed after backup. Estimated compute, including startup and collection, was approximately $0.0233; this is not a final settled invoice. No GPU resources remain. Exact responses, frozen vectors, environment, and logs are stored on persistent local disk under the ignored `private/` directory. Public numeric data, inspection notes, provenance, and figures are versioned.

To verify and regenerate the curve with the saved private response archive present:

```sh
PYTHONPATH=src .venv/bin/python scripts/analyze_strength_sweep.py --root .
MPLCONFIGDIR=work/matplotlib .venv/bin/python scripts/plot_strength_sweep.py artifacts/experiments/007-strength-sweep/run-001 --controls artifacts/experiments/003-benign-steering/run-001/heldout-summary.json
```
