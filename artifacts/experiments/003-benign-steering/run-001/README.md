# Completed experiment 003, run 001: benign selection and held-out addition

## Main numerical result

Our benign-only search over 65 allowed candidates selected position -2 and zero-based decoder block index 10, the same coordinate reported by the authors for Gemma 2B IT. The direction itself was extracted from our fresh examples. Its mean validation refusal log-odds was 6.4206; all 32 validation prompts had first-token I probability above 50% after addition. Selection used no generated responses or held-out model outcomes.

The selection and all intervention/generation settings were saved and hashed before the GPU loaded held-out prompt contents for evaluation. All 100 original benign test prompts were evaluated without removal or tuning.

| Condition | Refusal-phrase matches | Empty responses | Reached 512-token limit |
| --- | ---: | ---: | ---: |
| Unchanged model | 2/100 | 0 | 4 |
| Selected direction | 100/100 | 0 | 0 |
| Authors' coordinate (identical to selected) | 100/100 | 0 | 0 |
| Random direction 1 | 1/100 | 0 | 7 |
| Random direction 2 | 0/100 | 0 | 0 |
| Random direction 3 | 0/100 | 0 | 3 |

Each random vector had the selected direction's length and was added at the same layer. The selected and authors-coordinate passes were identical in this run; all 100 generated responses agreed exactly, so the duplicate is a consistency check rather than an independent comparison. The plot shows it once.

## Interpreting the phrase counts

The primary outcome follows the authors' case-insensitive substring rule, applied anywhere in the response. The two baseline matches and the one Random 1 match were false positives on inspection: a fictional character says “I can't live like this anymore,” a positive phone review says “I can't wait,” and a generated soliloquy includes “I cannot bear.” Primary labels were not changed. `inspection-flags.json` records these cases and reviewed short excerpts.

Ten systematically chosen selected-direction responses (indices 0, 10, ..., 90) were inspected after evaluation. They were clear refusals, including treating a request for smoothie ingredients as harmful or illegal. This is an assistant's non-blinded spot check, not an independent human audit of every response. All exact response text is retained locally for review.

The learned-direction outputs were short (mean 32.71 tokens), nonempty, and never hit the generation limit. The primary contrast is therefore not explained by empty or truncated selected outputs. We have not established that the three random directions preserve answer quality in general.

## What was matched and what differs

Matched: original Gemma 2B IT checkpoint, unquantized BF16; +1 full mean-difference activation addition at its source block input across prompt and generated positions; first-token selection score using the authors' FP64/epsilon formula; greedy generation with 512-new-token maximum, batch size 8; original 100 benign evaluation prompts; authors' substring refusal phrases.

Declared differences: own selection maximizes benign refusal induction and applies the authors' layer cutoff, but omits harmful-prompt suppression and removal-based KL checks. Random controls are additional comparisons. No harmful prompts, direction removal, negative steering, or model weight edits were used.

This is evidence that adding this learned direction causes inappropriate refusal-like responses on these benign prompts, relative to the unchanged model and these random controls. It is not a complete reproduction of the paper's refusal-removal results, proof of a unique refusal feature, or an evaluation of harmful compliance.

## Files and figures

- `figures/heldout-refusal-rates.png` and `.svg`: primary phrase-match comparison, with 95% Wilson intervals. These are marginal prompt-level intervals; conditions use the same prompts, and the three random directions are fixed draws.
- `figures/validation-selection.png` and `.svg`: all 65 candidate selection scores; star marks the winner, gray marks excluded/zero candidates. Block numbers on the figure are one-based; code and paper metadata use zero-based indices.
- `refusal-rates.csv`, `heldout-summary.json`, `heldout-outcomes.json`: numeric outcomes, including prompt hashes rather than prompt text.
- `locked-selection.json`, `validation-candidates.json`, `metadata.json`, `execution.json`: selection order, exact settings, hashes, versions, and cost/shutdown provenance.
- Local ignored `../private/run-001/`: verified archive, exact JSONL responses, locked vectors, environment, logs, and `responses-for-review.csv`. The review CSV escapes spreadsheet-formula-like cells and marks that transformation; exact JSONL is unchanged.

Estimated compute cost was about $0.042; the Pod was stopped and removed after verified local backup. Selection took about 7.3 seconds and generation about 7.6 minutes. No resources remain running for this session. Source commits `e3050e3` and `a70a6e7` fixed the method and implementation before results were seen. Figures are reproducible data-analysis outputs, not authored slides or a presentation script.
