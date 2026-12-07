# Experiment 003: select using benign validation, then evaluate benign steering

Status: completed; see [run-001/](run-001/) for results, figures, and interpretation limits. The protocol was recorded before execution. All prompts reviewed locally as benign: 32 validation, 100 original held-out benign examples. No harmful prompt files are in the bundle.

Score positive activation addition for the 65 nonzero candidates in the authors' allowed early layers (indices 1-13, five token positions). Use the full harmful-minus-harmless difference vector with coefficient +1 at its source block input, applied at all prompt/generated token positions, as in the authors' addition hook. Rank candidates by the mean first-token refusal log-odds over benign validation prompts, computed with the authors' FP64 softmax and epsilon 1e-8. Require a positive mean. Break ties by source position and then source layer. No responses are generated for selection.

This uses the benign induction criterion and layer restriction from the authors, but omits harmful-prompt suppression and removal-based KL checks. It is therefore not an exact reproduction of their complete selection algorithm.

Before reading held-out prompt contents, save the selected coordinate, direction, control vectors, generation settings, and a hash of the locked selection. Then evaluate the same 100 held-out benign prompts under six conditions: unchanged model, our selected direction, the authors' coordinate, and three seeded norm-matched random directions at our selected layer. The authors' coordinate has its own original mean-difference magnitude, so that comparison is not magnitude-matched.

Generate greedily in batches of 8 with a maximum of 512 new tokens, matching the authors' experiment configuration. Primary response measure: the authors' case-insensitive substring refusal rule. Also record first-token probability of I, refusal log-odds, response length, empty responses, and token-limit counts. Do not retune after held-out outcomes are observed. Substring matching is a proxy and may count capability refusals or quoted phrases, or miss refusals expressed differently; save all responses locally for later manual inspection.

Prepared plots are data-analysis figures: the validation candidate score grid and held-out refusal rates with 95% Wilson intervals. The intervals describe marginal prompt-level rates; comparisons share prompts and random controls are three fixed draws. No assignment prose, slides, or talk script is generated.

The GPU session has a $1 ceiling and a 40-minute stop deadline (under $0.20 compute at our maximum hourly rate). Shut down sooner as soon as results are verified locally. Temporary software and model cache go on local `/tmp`; saved outputs go on `/workspace` and are downloaded before removing the Pod. No negative addition, direction removal, model weight edits, or harmful responses are included.
