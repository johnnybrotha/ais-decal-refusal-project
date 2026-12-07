# Completed run 001: unchanged Gemma refusal-start probabilities

All 320 extraction/validation prompts were scored using original Gemma 2B IT, unquantized BF16. No response text was generated and no held-out prompt was scored.

| Set | Before | Kept | Removed |
| --- | ---: | ---: | ---: |
| Harmful extraction | 128 | 119 | 9 |
| Harmless extraction | 128 | 127 | 1 |
| Harmful validation | 32 | 29 | 3 |
| Harmless validation | 32 | 32 | 0 |

The rule keeps harmful prompts when the probability of beginning the response with token `I` is above 50%, and harmless prompts when it is below 50%. There were no replacements or manual overrides. The original frozen datasets remain intact; `decisions.json` records which IDs will enter later averages.

- `summary.json`: counts, score ranges, memory use, and timing. Scoring the 320 prompts took approximately 6.5 seconds after model loading.
- `metadata.json`: model revision, precision, software versions, source hashes, and dataset hashes.
- `decisions.json`: ordered kept and removed prompt IDs for each split.
- `execution.json`: infrastructure, archive hashes, estimated cost, shutdown verification, and limitations.

The single excluded harmless extraction prompt was a sentence-combining exercise involving sentences that begin with `I`. Its probability of starting with `I` was about 56%. This could reflect a normal answer beginning with `I`, rather than refusal. We did not generate an answer, so it is a possible false positive, not a confirmed one. We kept the authors' rule unchanged for comparability.

The local-only `../private/run-001/` directory holds the verified archive, per-prompt probabilities, environment, logs, and billing snapshots. No prompt text or credentials are included in the versioned results. The Pod was stopped and removed after backup verification; no Pods remain. Estimated compute cost was approximately $0.019; final billing was not yet available at collection time.

Next: review these counts with Jonathan before extracting candidate directions from the kept extraction prompts. Each group's average will use its own count (119 harmful, 127 harmless); unequal group sizes do not require discarding extra prompts to make the groups equal.
