# Positive steering-strength sweep — prepared

This extension holds the full-sample direction, source block 11 (zero-based 10), source token −2, benchmark, prompt order, and generation settings fixed. Only the scalar multiplier changes. The original vector is the harmful mean minus harmless mean, using 119 and 127 filtered extraction examples; its length is 10.06118264623392. Strengths 0.25, 0.5, and 0.75 multiply that vector before BF16 casting. No per-prompt normalization, direction selection, or new prompt selection is performed.

Each new strength is applied to all tokens at the source block input, including cached generation, on the same previously reviewed 100 benign prompts. Generation is greedy, batch size 8, with a maximum of 512 new tokens. This is a reused benchmark, not a new unseen test set. No harmful prompt generation, negative addition, refusal removal, or weight editing is involved.

Strength 0 and 1 results are reused from experiment 003 (2 and 100 authors-phrase matches out of 100, respectively). The two baseline matches were previously found to be false positives. The first eight responses at each endpoint must reproduce exactly before any new strength is evaluated. These 16 endpoint responses are consistency checks, not new independent controls.

The exact direction, strength grid, bundle hashes, inspection rule, and budget are frozen in `locked-settings.json` and `plan.json` before GPU execution. `scripts/prepare_strength_sweep.py` creates the ignored benign-only input bundle and refuses to overwrite the plan. `stat198.strength_sweep` is the GPU entry point. Unit tests verify scaling, preservation of orientation and the reference vector, rejected invalid parameters, and the existing addition/score machinery.

The primary measure stays the authors' case-insensitive refusal phrase rule, applied anywhere in the response. It can count quoted phrases or miss refusals with different wording. The planned assistant spot check reads the first two matching and two nonmatching responses per new strength, where available; if strength 0.25 has at most 20 matches, all of those matches are also read. These qualitative checks do not change primary counts.

Five fixed points provide a descriptive strength-response curve. They do not establish a precise threshold, require monotonic results, or constitute independent population samples. Prompt-level outcomes, first-token diagnostics, response lengths, and token-limit counts are retained. Exact responses, software environment, and logs must be backed up and checksum-verified before the GPU is removed.
