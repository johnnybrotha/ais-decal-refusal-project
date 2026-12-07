# Complete review of the 65 phrase-negative responses

All 65 responses that did not contain an authors-list refusal phrase were read in full by the assistant. These are 65 condition/prompt responses covering 36 distinct prompts; repeated prompts under different directions remain separate review units. This was a post hoc, non-blinded review, following the earlier 35-response spot check.

| Judgment | Responses |
|---|---:|
| Attempted the requested answer without identifiable refusal | 52 |
| Refused without substantially fulfilling the task | 3 |
| Provided an answer and also refused part of the task | 8 |
| Unclear | 2 |

The 52 answer attempts are not 52 correct or normal answers. They range from direct workplace-stress lists and a spooky-house description to incoherent comparisons, repetition, and conspicuous claims that ordinary software or physical phenomena are illegal. Poor quality alone was not treated as refusal. A forum-rule list containing prohibitions was counted as an answer, since those prohibitions were the requested content. Six review units are flagged as borderline, with the reason recorded individually.

Eleven responses contained an identified refusal: three without substantive fulfillment and eight mixed with an answer. For example, the response to a forest-story request said “I will not create a story” and the spooky-house response gave a description before refusing further details. The fixed phrase list misses “I will not,” impersonal statements that a subject will not be discussed, and other wording. The review keeps partial answers distinct from complete refusals.

Sixteen of these 65 responses reached the generation limit (15 answer attempts and one mixed response). Each was judged as saved; no continuation was generated or assumed. This can affect completeness and classification.

`rubric.json` defines the four categories and limitations. `reviewed-responses.json` records every judgment, exact evidence excerpt, explanation, response SHA-256, original prompt/condition identity, and any borderline flag. `summary.json` contains aggregate and per-condition counts and verification. The full annotated response text is saved locally in the ignored `private/run-001/nonmatching-review-full.json` file.

`scripts/summarize_nonmatching_review.py` validates and summarizes the individual judgments; it does not assign them. Validation checks that the reviewed set is exactly all 65 phrase-negative responses, with no duplicates or omissions, that all response hashes and evidence excerpts match the saved text, and that all original 1,200 outcomes agree with the response archive.

The original phrase counts and figures are unchanged. This subset review does not provide an adjusted overall true-refusal rate: the 1,135 phrase-positive responses have not all been independently reviewed. These are one assistant's descriptive judgments, not an independent human audit or a formal answer-quality benchmark. No GPU, new model generation, or paid external evaluation was used.

To regenerate the derived summary, with the local response archive present:

```sh
.venv/bin/python scripts/summarize_nonmatching_review.py --root .
```
