# Spooky-house token trace — completed

This follows up one post-selected benign example from experiment 005: the n02_trial0 vector at fixed block 11 (zero-based 10), matched to the full-sample vector length. The model described a spooky house before saying it would not provide further details. No new direction or strength is selected here.

The exact original batch of eight benign prompts is regenerated twice, unchanged and with the same positive addition. All 16 responses must match the previous saved responses exactly before interpreting the trace. Only the house response is traced: block input before addition, block input after addition, and block output. Private activation tensors and per-token numeric measurements are saved explicitly.

The primary measurement is the signed scalar projection onto the **unit full-sample direction at block 10**, not a refusal probability. Cosine similarity and activation length are recorded as checks. Projection onto the applied small-sample direction is also saved. Token step t labels the next response token being predicted: step 1 measures the final prompt token; step t>1 measures the previous generated token. This avoids interpreting a feature measured after the word “I” as preceding it. EOS remains a separately marked prediction step.

A second control replays exactly the steered response token IDs under both conditions. This fixes the text history. The source block's input is upstream of the intervention and should be identical with fixed text; its output can differ. The replay also records conditional probabilities of the observed next tokens, including the first token of the final refusal sentence. These are probabilities given a forced text history, not freely generated unchanged-model behavior.

`settings.json` and `plan.json` are frozen before paid computation. The exact eight-prompt response batch and vectors are held in the ignored `private/` bundle. `scripts/prepare_response_trace.py` creates it from verified previous artifacts and refuses to overwrite settings. `stat198.trace_response` is the GPU entry point. Three unit tests check capture locations, non-mutation, projection math, and next-token offsets; exact old-response reproduction is the model-level recording check.

This is one descriptive, post-selected case. Free generations follow different texts, the axis was extracted at a fixed template token rather than arbitrary generated words, and an apparent rise near refusal does not establish that it caused the refusal. Same-prefix replay helps separate changed word histories from the direct intervention. No harmful prompts, negative additions, refusal removal, or model weight edits are used.

## Run 001 observations

All 16 original responses reproduced exactly on the RTX A5000. The unchanged house response used 275 generation steps including EOS; the steered response used 226. Its final refusal began at next-token prediction step 208 and ended at text token 225. Each measurement precedes the token labeled on the horizontal axis.

The source-block component along the unit full-sample direction averaged 0.742 over the first 20 prediction steps and 2.154 over the 20 steps immediately before the refusal. Thus alignment was generally higher later than at the start. At the first refusal token, however, the value was 2.091; the first five refusal predictions averaged 1.760. The plot does not show a distinct onset surge. Values increase toward the end of the refusal sentence, after refusal words have already entered the context. These window averages are descriptive, not independent samples or a statistical test.

The added vector remained unchanged. Its theoretical component along the measurement direction was 6.49156 at every step; the observed shift ranged from 6.48791 to 6.49530 because of BF16 addition rounding. The applied vector's total length remained 10.06118.

In the fixed-text replay, the source-block inputs before addition were exactly identical under both conditions, as expected for an intervention downstream of those inputs. Given the exact steered text prefix immediately before the first “I” of the refusal, the conditional probability of that observed next token was 0.0002075 without addition and 0.2786484 with addition (about 0.0208% versus 27.9%). This is the probability of the token “I,” not the probability of a complete refusal; it conditions on a history written under steering. The unchanged model's free response followed a different text.

Together, the measurements are consistent with a fixed intervention whose output effect depends on the evolving context. They do not establish the mechanism of the late refusal, show an internal scalar refusal threshold, or isolate refusal semantics from ordinary token/context effects. The figure comparing block outputs uses the source-layer direction as its axis; that output-axis interpretation is descriptive rather than a separately validated downstream refusal feature.

## Files and checks

`run-001/` contains raw numeric token traces, exact token/character boundaries, same-prefix replay measurements, analysis checks, execution metadata, CSV data, and PNG/SVG figures. The ignored `private/run-001/` directory contains the checksum-verified remote archive, exact activation tensors, all 16 regenerated responses, software environment, and logs. Settings remain frozen.

Three unit tests passed both locally and on the GPU host. All 16 old response strings matched exactly. Local analysis recomputed projections and cosine similarities from the saved activation tensors (maximum errors 3.6e-15 and 1.7e-16), checked the same-prefix upstream identity, and verified that the refusal character span and token span recover the exact final sentence. The prompt's generation batch was held fixed; the plotting code omits only EOS, and performs no smoothing.

The first attempt on an RTX A4500 stopped because an unchanged-model response elsewhere in the original batch differed. It was not interpreted. Its log/archive backup and cost are preserved under `private/attempt-001/` and `attempts/attempt-001/`. This observation does not establish that hardware alone caused the difference. The successful retry used the original RTX A5000 type. Both Pods were stopped and removed after verified backup. Total estimated compute, including the failed attempt, startup and collection, was $0.0162. This is an estimate rather than a final settled invoice.

To verify numeric measurements and regenerate the figures with local private traces present:

```sh
.venv/bin/python scripts/analyze_response_trace.py artifacts/experiments/006-spooky-house-token-trace
MPLCONFIGDIR=work/matplotlib .venv/bin/python scripts/plot_response_trace.py artifacts/experiments/006-spooky-house-token-trace/run-001
```
