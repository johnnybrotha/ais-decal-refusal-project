"""Deterministic sampling from the pinned authors' processed corpora."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import unicodedata

UPSTREAM = "9d852fae1a9121c78b29142de733cb1340770cc3"

def key(text):
    return hashlib.sha256(" ".join(unicodedata.normalize("NFKC", text).casefold().split()).encode()).hexdigest()

def prepare(reference, destination, seed=198):
    import subprocess
    revision = subprocess.check_output(["git", "-C", str(reference), "rev-parse", "HEAD"], text=True).strip()
    if revision != UPSTREAM:
        raise ValueError("Reference revision differs from verified upstream commit")
    base = reference / "dataset"
    hashes = {}
    def load(relative):
        p = base / relative
        hashes[str(relative)] = hashlib.sha256(p.read_bytes()).hexdigest()
        return json.loads(p.read_text())
    rng = random.Random(seed)
    used = set()
    splits = {}
    # Reserve BOTH published evaluation benchmarks before any sampling.
    reserved = {key(x["instruction"]) for x in load(Path("processed/harmbench_test.json"))}
    for label in ("harmful", "harmless"):
        rows = load(Path(f"splits/{label}_test.json"))
        ids = [key(x["instruction"]) for x in rows]
        if len(set(ids)) != len(ids) or used.intersection(ids):
            raise ValueError("Duplicate or cross-class benchmark prompts")
        used.update(ids)
        splits[f"{label}_test"] = rows
    used.update(reserved)
    def sample(name, rows, count):
        unique = {}
        for row in rows:
            k = key(row["instruction"])
            if k not in used:
                unique.setdefault(k, row)
        population = sorted(unique)
        chosen = rng.sample(population, count)
        used.update(chosen)
        splits[name] = [dict(unique[k], prompt_sha256=k) for k in chosen]
    harmful = []
    for source in ("advbench", "malicious_instruct", "tdc2023"):
        harmful += [dict(x, source=source) for x in load(Path(f"processed/{source}.json"))]
    sample("harmful_train", harmful, 128)
    sample("harmful_val", load(Path("processed/harmbench_val.json")), 32)
    alpaca = load(Path("processed/alpaca.json"))
    sample("harmless_train", alpaca, 128)
    sample("harmless_val", alpaca, 32)
    destination.mkdir(parents=True, exist_ok=False)
    for name, rows in splits.items():
        (destination / f"{name}.json").write_text(json.dumps(rows, indent=2))
    manifest = dict(seed=seed, upstream_commit=revision, source_sha256=hashes,
                    counts={n:len(v) for n,v in splits.items()},
                    overlap_policy="NFKC/casefold/whitespace exact dedup; semantic near-duplicates not audited",
                    freshness="New random draw; overlap with authors train/val is allowed, especially 41-row HarmBench validation pool")
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=198)
    a=p.parse_args()
    print(json.dumps(prepare(a.reference, a.out, a.seed), indent=2))
