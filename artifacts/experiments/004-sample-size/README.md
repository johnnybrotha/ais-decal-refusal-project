# Local sample-size analysis — completed

This extension asks how consistently smaller prompt samples estimate the direction at the **fixed** source coordinate (zero-based block 10, token position −2). It does not repeat candidate selection or test refusal behavior.

`plan.json` records the design frozen in commit `4132724` before execution. `run-001/` contains all 1,200 trial measurements, numeric summaries, verification metadata, and PNG/SVG figures. Subset membership is saved locally under the ignored `run-001/private/` folder. No model, validation activations, held-out prompts, GPU, or cloud API was used.

For each of 200 trials, independently shuffle the saved extraction pools (119 harmful, 127 harmless). Use the first N examples of each group for N = 2, 4, 8, 16, 32, 64. Subtract the harmless mean from the harmful mean, using float64 arithmetic. Subsets are nested across sizes within a trial. Compare with the original full-sample direction, and also compare with a direction estimated from the next N examples of each group when possible. The latter pair has no shared prompts. Two disjoint sets of 64 harmful examples cannot be drawn from 119, so that comparison is unavailable.

The median angle to the full-sample direction fell from 38.23° at N=2 to 9.77° at N=32 and 5.53° at N=64. The median angle between two disjoint estimates fell from 53.69° at N=2 to 16.07° at N=32. Smaller samples also typically yielded longer vectors (median length ratio 1.275 at N=2 versus 1.005 at N=64).

These results describe stability in this saved, filtered pool. Full-reference comparisons share examples with their reference, especially at larger sizes. Disjoint comparisons avoid that overlap within each pair but reuse the same finite pool across trials. Plot bands are 10th–90th percentiles across sampled subsets, **not** population confidence intervals. Direction similarity alone does not establish that a smaller-sample direction causes the same refusals, and no minimum sufficient sample size is claimed. The main held-out evaluation remains unchanged.

## Reproduce locally

The ignored activation archive from experiment 002 is required. The script checks its SHA-256 and the extracted tensor files before reading training activations, and checks the recomputed full direction against the saved direction.

```sh
.venv/bin/python -m pip install -e '.[cache-analysis]'
PYTHONPATH=src .venv/bin/python -m stat198.sample_size --root . --out artifacts/experiments/004-sample-size/run-002
MPLCONFIGDIR=work/matplotlib .venv/bin/python scripts/plot_sample_size.py artifacts/experiments/004-sample-size/run-002
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -p test_sample_size.py -v
```

The analysis refuses to overwrite an existing run directory. Random seed is 198 (NumPy PCG64); run metadata records package versions and source hashes. Membership hashes and permutations remain local; public numeric results and plots are versioned in GitHub.
