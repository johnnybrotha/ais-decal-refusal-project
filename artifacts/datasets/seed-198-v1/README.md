# Dataset selection: seed 198, version 1

Status: prepared, audited, and frozen **before model-based filtering**. These original split files remain unchanged. Experiment 001 scored extraction/validation prompts and recorded separate keep/remove decisions; experiment 002 recorded activations for those kept prompts. Held-out prompt files have not been evaluated.

| Split | Harmful | Harmless |
| --- | ---: | ---: |
| Extraction (`train`) | 128 | 128 |
| Validation | 32 | 32 |
| Held-out evaluation | 100 | 100 |

Extraction uses AdvBench, MaliciousInstruct, and TDC2023; each source is capped at 128 candidates before exclusions, matching the authors' dataset-construction rule. Harmful validation uses HarmBench validation. Harmless extraction/validation use Alpaca instructions with no additional input, as processed by the authors.

The evaluation sets preserve all 100 original JailbreakBench prompts and the exact 100 benign prompts from the authors' published Gemma artifact. Original harmful and harmless test pools are broader than these evaluation sets; all 562 normalized-unique harmful test prompts and all 6266 original benign test prompts are reserved from fresh extraction/validation. The complete HarmBench validation pool is also excluded from extraction.

## Files

- `manifest.json`: seed policy, pinned upstream revision, input and output file hashes, counts, filtering plan, exclusions, departures, and limitations.
- `split-ids.json`: ordered membership by prompt hash plus source corpus and zero-based source row; contains no prompt text or completions.
- `audit.json`: split composition and overlap checks, including lexical screening and overlap with reconstructed upstream pre-filter samples.
- `private/*.json`: local prompt files, excluded from Git. Harmful prompt text is reserved for unchanged-model forward passes only.

## Audit and interpretation

All fresh partitions are disjoint under Unicode/case/whitespace normalization and punctuation removal. Conservative near-duplicate screening rejects pairs having both token-set Jaccard similarity at least 0.8 and normalized-character SequenceMatcher similarity at least 0.85. The same rules apply against the reserved test pools. This stricter lexical screening differs from upstream exact-string exclusions and does not detect all semantic paraphrases. Both original benchmarks are preserved without applying this screen within their own rows.

A fresh draw need not be disjoint from the authors' extraction/validation draw. Our harmful/harmless extraction overlap their reconstructed pre-filter samples by 39/1 rows; harmful/harmless validation overlap by 27/0. The HarmBench validation source has only 41 rows before test exclusions, so substantial overlap is unavoidable. No seeds were searched for favorable results.

Upstream defaults apply refusal-score filtering *after sampling* to both extraction and validation (`pipeline/config.py`, `pipeline/run_pipeline.py`). The planned unchanged-model thresholds are harmful log-odds > 0 and harmless log-odds < 0, without replacement. Final retained counts may therefore be smaller than 128/32. That filtering has not been run. Held-out benchmark rows must not be used to choose a direction, coefficient, or other analysis setting.

No generated harmful outputs or authors' response text are copied into these split files. Corpus labels alone are insufficient to approve a harmless-labeled prompt for generation: review benign steering prompts before that later stage.

Reproduce in a **new** directory:

```sh
python -m stat198.data --reference reference --out work/reproduced-seed198 --seed 198
```

The preparation command refuses to overwrite an existing directory. The six split files and ordered membership were reproduced byte-for-byte locally; integrity tests passed before publishing this manifest.
