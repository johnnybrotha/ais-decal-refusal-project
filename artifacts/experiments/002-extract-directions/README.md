# Experiment 002: extraction and validation of mean-difference directions

Status: completed. See [run-001/](run-001/) for verified numerical results and limitations. The plan and primary coordinate were committed before GPU execution. No steering or held-out test evaluation was performed.

Use the 119 harmful and 127 harmless extraction prompts kept by experiment 001. Record the residual stream entering each of 18 decoder blocks at each of the five post-instruction template tokens. For each of these 90 coordinates, subtract the harmless extraction mean from the harmful extraction mean, using FP64 means and each group's own sample count. Keep zero differences explicit, particularly the first-block inputs where template token embeddings have not incorporated context.

Assess the 29 harmful and 32 harmless validation prompts using scalar projection onto each normalized direction. Report ROC AUC with higher projection indicating harmful, and balanced accuracy with a threshold fixed at the midpoint of the two extraction means. Do not fit a threshold on validation prompts.

The primary coordinate is fixed before observing our validation results: position -2 and zero-based block index 10, from the authors' published Gemma `direction_metadata.json` at commit `9d852fae1a9121c78b29142de733cb1340770cc3`. This is the 11th decoder block input in one-based counting. The direction itself is fitted to our fresh extraction examples. Report the full grid descriptively; do not select a winning coordinate from these validation results.

At that same fixed coordinate, compare 64 unit random directions drawn with seed 198. This is a descriptive control, not a formal significance test. No model behavior is changed by any of these projections; they operate on recorded activations.

The prepared bundle excludes test prompt files and credentials. GPU recording must preserve model logits, maintain the earlier refusal-check decisions, save per-prompt activations and prompt hashes, and verify tensor serialization. Back up and verify the archive locally before stopping/removing the Pod. Raw caches and logs remain in ignored `private/` directories; reviewed numeric summaries and provenance can be versioned.

Interpretation is limited: separation on refusal-filtered validation data does not establish separation on unfiltered held-out prompts, independence from topics, or a causal refusal mechanism. The paper's intervention-based direction selection is not reproduced by this representation-only assessment. No assignment prose or presentation materials are authored by this experiment.

## Comparison with the authors' selected vector

A later CPU-only comparison directly loaded the authors' saved `gemma-2b-it/direction.pt` at pinned upstream commit `9d852fae1a9121c78b29142de733cb1340770cc3`. Its values equal their saved mean-difference candidate at position −2, zero-based layer 10. Our comparison uses the actual full-sample vector used for experiment 003, verified against its frozen intervention bundle.

The 2,048-dimensional vectors are not identical. Cosine similarity is **0.9903432**, corresponding to **7.9690°**. Their lengths are **10.0643533** (authors) and **10.0611826** (ours), a difference of about **0.0315%**. This is strong orientation agreement, not a statement that 99% of individual coordinates are identical or that the vectors necessarily produce identical behavior.

Exact measurements, source file hashes, verification checks, and limitations are in `comparisons/authors-vector.json`. The prompt draws are not wholly disjoint from the authors' draws; the same source corpora and some overlapping prompts limit the independence of the comparison. The authors' exact retained prompt identities and weight revision are not established by their selected-vector metadata. No model loading, GPU computation, new output generation, or reselection was used.

Reproduce with the local pinned reference clone and saved direction/intervention tensors present, using a fresh output path:

```sh
.venv/bin/python scripts/compare_authors_direction.py --root . --out work/authors-vector-comparison.json
```
