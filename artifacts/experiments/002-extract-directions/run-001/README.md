# Completed experiment 002, run 001: mean differences and validation

This is an analysis record, not assignment prose or presentation material.

## What was computed

For each of five post-instruction token positions and 18 decoder block inputs, compute the average activation over 119 harmful extraction prompts and separately over 127 harmless extraction prompts. The candidate vector is the harmful average minus the harmless average. Unequal group counts are handled by separate averages; no extra prompts were discarded to balance the groups.

This produces 90 coordinate slots, of which 85 have a nonzero difference. The five zero differences occur before the first transformer block, where fixed template token embeddings have not yet incorporated the user instruction. No directions are averaged across positions or layers.

## Fixed comparison and result

Before validation was examined, the primary coordinate was fixed to the authors' published Gemma coordinate: position -2 (`model` in the suffix), zero-based block index 10 (the 11th decoder block input). This coordinate was not selected by maximizing our validation scores. The direction at that coordinate was fitted only to our extraction prompts.

The recorded validation vectors were projected onto the normalized direction to give one scalar score per prompt. All 29 harmful validation prompts scored above all 32 harmless validation prompts: ROC AUC = 1.0. A threshold fixed at the midpoint of the two extraction means also classified all 61 correctly, with balanced accuracy 1.0. Validation data were not used to fit that threshold.

Across the full grid, 24 slots achieved AUC 1.0. These are related representations across layers/positions, not 24 independently established refusal mechanisms. The primary result does not depend on choosing one of these after seeing the grid.

At the fixed coordinate, none of 64 seeded random directions achieved perfect separation, even allowing either sign. The best either-sign AUC among these was approximately 0.9483. Some random directions were quite discriminative. Their signed median AUC near 0.5 is not, by itself, evidence that the learned direction is unique or refusal-specific. This comparison is descriptive, not a formal significance test.

## Checks, storage, and cost

- All 307 cached prompts still passed the earlier keep rule; removed prompts were not re-scored and the prior mask was not changed.
- One no-op hook check per split confirmed identical next-token logits with and without activation recording. All cached activations and candidate vectors were finite.
- A small Torch test verified unequal-size means, zero differences, and validation calculations before the model was loaded.
- The exact same Gemma weights and BF16 precision were used, on an RTX 4000 Ada instead of the prior A5000. Maximum absolute difference from prior refusal log-odds was approximately 0.3404; no kept prompt crossed its threshold.
- GPU recording and per-split checkpointing took approximately 16.4 seconds. The slow initial install on shared storage was stopped; setup succeeded on local `/tmp` storage. Peak allocated GPU memory was approximately 4.7 GiB.
- Full cached activations, mean differences, unit directions, and logs are stored locally in `../private/run-001/recorded-directions/private/`. The archive was downloaded and SHA-256 verified before shutdown. The Pod was stopped and removed; no Pods remain. Estimated compute cost: approximately $0.041, including setup and collection. Billing snapshots can lag final charges.

Versioned numeric files: `summary.json`, `candidate-metrics.csv`, `validation-projections.json`, `analysis-checks.json`, `metadata.json`, and `execution.json`. Source protocol commit before execution: `ec608ca`.

## Interpretation limits

This demonstrates that a one-dimensional projection learned from extraction data distinguishes the two groups on this filtered validation set. It does not show that the direction uniquely represents refusal rather than related content differences, or that intervening on it changes refusal behavior. Both prompt groups were screened by the model's first-token refusal proxy. No unfiltered held-out benchmark evaluation, harmful response generation, ablation, weight changes, or benign steering was performed.

The original paper's intervention-based candidate selection has not been reproduced here. The next causal check would add a direction to benign prompts and compare the unchanged model and random-direction controls, using validation to fix choices before final held-out evaluation.
