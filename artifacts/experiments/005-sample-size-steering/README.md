# Equal-length sample-size steering — prepared

Twelve frozen directions come from trials 0, 1, and 2 of experiment 004 at N=2, 8, 32, and 64 prompts from each group. Each is scaled to the original full-sample vector length, 10.06118264623392, before casting to the model's BF16 dtype. Source block 11 (zero-based 10) and source token −2 remain fixed. Vectors are added positively at every token position at the source block input, including cached generation. No layer or strength selection is repeated.

Each vector is evaluated on the same previously reviewed 100 benign benchmark prompts. These prompts have been evaluated before; this is an extension on a reused benchmark. Existing unchanged-model and full-vector controls from experiment 003 are reused. The first batch of 8 responses for each control is regenerated and must match the earlier responses exactly before subset evaluation begins.

`locked-settings.json` and `plan.json` are frozen before model execution. The ignored `private/` folder retains the exact vectors, benign-only GPU input bundle, and eventual response backup. No harmful prompt text is sent for generation. No refusal removal or model weight modification is performed. Local and remote shutdown deadlines constrain cost; results must be downloaded and checksum-verified before the Pod is removed.

Reproduction requires the local activation caches and original response archive. `scripts/prepare_sample_size_steering.py` checks the caches, reconstructs the predetermined subsets, matches their saved angles, rescales the vectors, and creates the bundle. It refuses to overwrite an existing plan. The GPU entry point is `python -m stat198.sample_size_steering --bundle <bundle-directory> --out <new-run-directory>`.

Equal added vector length controls the size of the perturbation, not the eventual size of its effect after model normalization. Phrase matching is the authors' imperfect proxy for refusal; generated responses also require inspection. Three subset draws are descriptive and do not support precise population claims. Trials use nested sizes and reuse the same finite extraction pool.
