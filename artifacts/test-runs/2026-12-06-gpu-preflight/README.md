# Test run: benign GPU preflight

Status: passed; GPU stopped and Pod removed after local backup verification.

Purpose: check model access, exact chat template, residual-stream recording, no-op hook behavior, serialization, memory use, and forward-pass timing on an A5000. This run does not sample research corpora, generate text, extract a refusal direction, or apply steering.

- `summary.json`: versioned, human-readable measurements and provenance.
- `raw/`: ignored local files, including `preflight.tar.gz`, session and billing snapshots, and extracted `preflight/` contents (`activations.pt`, `report.json`, package list, logs, checksums, completion marker).

The directory is named for Jonathan's local date, December 6, 2026. API timestamps use UTC. Moving the artifacts did not change their contents or checksums.
