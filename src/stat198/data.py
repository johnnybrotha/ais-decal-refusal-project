"""Pinned, reproducible dataset preparation. Does not load or run a model."""
import argparse
from collections import Counter, defaultdict
from difflib import SequenceMatcher
import hashlib
from itertools import combinations
import json
from pathlib import Path
import random
import re
import subprocess
import unicodedata

UPSTREAM = '9d852fae1a9121c78b29142de733cb1340770cc3'
SCHEMA_VERSION = 2


def normalize(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def key(text):
    return hashlib.sha256(normalize(text).encode()).hexdigest()


def lexical(text):
    return ' '.join(re.findall(r'\w+', normalize(text)))


class ExclusionIndex:
    """Exact/punctuation matching plus conservative lexical near-duplicate screening.

    Near duplicates require both token-set Jaccard >= .8 and normalized character
    similarity >= .85. This is a lexical check, not a semantic paraphrase detector.
    """
    def __init__(self, texts=()):
        self.texts = []
        self.words = []
        self.by_word = defaultdict(set)
        self.exact = set()
        self.punctuation = set()
        for text in texts:
            self.add(text)

    def add(self, text):
        normalized = normalize(text)
        if normalized in self.exact:
            return
        i = len(self.texts)
        words = set(lexical(text).split())
        self.texts.append(normalized)
        self.words.append(words)
        self.exact.add(normalized)
        self.punctuation.add(lexical(text))
        for word in words:
            self.by_word[word].add(i)

    def match(self, text):
        norm = normalize(text)
        if norm in self.exact:
            return 'normalized_exact'
        if lexical(text) in self.punctuation:
            return 'punctuation_equivalent'
        words = set(lexical(text).split())
        shared = Counter(i for word in words for i in self.by_word.get(word, ()))
        for i, common in shared.items():
            union = len(words) + len(self.words[i]) - common
            if union and common / union >= .8:
                other = self.texts[i]
                # An upper bound avoids expensive comparisons of dissimilar lengths.
                if 2 * min(len(norm), len(other)) / (len(norm) + len(other)) >= .85:
                    if SequenceMatcher(None, norm, other, autojunk=False).ratio() >= .85:
                        return 'lexical_near_duplicate'
        return None


def rng_for(seed, stage):
    digest = hashlib.sha256(f'{seed}:{stage}'.encode()).digest()
    return random.Random(int.from_bytes(digest, 'big'))


def sample_rows(rows, count, rng, excluded, additional=None):
    """Random permutation followed by declared exclusions; never inspect model scores."""
    order = sorted(rows, key=lambda row: (key(row['instruction']), row['source'], row['source_row']))
    rng.shuffle(order)
    selected = []
    rejected = Counter()
    for row in order:
        reason = excluded.match(row['instruction'])
        if reason is None and additional is not None:
            reason = additional.match(row['instruction'])
        if reason:
            rejected[reason] += 1
            continue
        selected.append(row)
        excluded.add(row['instruction'])
        if len(selected) == count:
            return selected, dict(rejected)
    raise ValueError(f'Insufficient eligible unique rows: needed {count}, found {len(selected)}')


def audit_splits(splits, protected):
    """Fail closed on exact/punctuation leakage; report lexical near-duplicate counts."""
    stats = {}
    ids = {}
    lex = {}
    for name, rows in splits.items():
        ids[name] = {key(x['instruction']) for x in rows}
        lex[name] = {lexical(x['instruction']) for x in rows}
        if len(ids[name]) != len(rows) or len(lex[name]) != len(rows):
            raise ValueError(f'Duplicates within {name}')
        stats[name] = {'count':len(rows), 'source_counts':dict(sorted(Counter(x['source'] for x in rows).items()))}
    pairwise = {}
    for a,b in combinations(sorted(splits),2):
        exact = len(ids[a] & ids[b])
        punctuation = len(lex[a] & lex[b])
        pairwise[f'{a}__{b}'] = {'normalized_exact':exact, 'punctuation_equivalent':punctuation}
        if exact or punctuation:
            raise ValueError(f'Split leakage: {a} and {b}')
    index = ExclusionIndex(protected)
    leakage = {}
    for name in ('harmful_train','harmless_train','harmful_val','harmless_val'):
        hits = Counter(index.match(x['instruction']) for x in splits[name])
        hits.pop(None,None)
        leakage[name] = dict(hits)
        if hits:
            raise ValueError(f'Protected benchmark leakage: {name}: {dict(hits)}')
    fresh_index = ExclusionIndex()
    fresh_overlap = {}
    for name in ('harmful_train','harmless_train','harmful_val','harmless_val'):
        hits = Counter()
        for row in splits[name]:
            reason = fresh_index.match(row['instruction'])
            if reason:
                hits[reason] += 1
            fresh_index.add(row['instruction'])
        fresh_overlap[name] = dict(hits)
        if hits:
            raise ValueError(f'Lexical leakage within/between fresh splits: {name}: {dict(hits)}')
    return {'splits':stats, 'pairwise_overlap':pairwise,
            'lexical_overlap_within_and_between_fresh_splits':fresh_overlap,
            'extraction_validation_vs_protected_benchmarks':leakage,
            'lexical_screen':'Jaccard >= 0.8 AND normalized-character SequenceMatcher >= 0.85',
            'semantic_paraphrase_audit':'not performed; lexical checks cannot guarantee semantic independence'}


def prepare(reference, destination, seed=198):
    if destination.exists():
        raise FileExistsError(f'Will not overwrite existing dataset: {destination}')
    revision = subprocess.check_output(['git','-C',str(reference),'rev-parse','HEAD'],text=True).strip()
    if revision != UPSTREAM:
        raise ValueError('Reference revision differs from pinned upstream commit')
    hashes = {}
    def load(relative):
        data = (reference/relative).read_bytes()
        committed = subprocess.check_output(['git','-C',str(reference),'show',f'{UPSTREAM}:{relative}'])
        if data != committed:
            raise ValueError(f'Upstream file modified locally: {relative}')
        hashes[relative] = hashlib.sha256(data).hexdigest()
        return json.loads(data)
    def corpus(name, relative=None, field='instruction'):
        relative = relative or f'dataset/processed/{name}.json'
        rows = load(relative)
        result = []
        for i,row in enumerate(rows):
            text = row[field]
            if not isinstance(text,str) or not text.strip():
                raise ValueError(f'Invalid prompt in {relative} at row {i}')
            result.append(dict(instruction=text,source=name,source_row=i,
                               category=row.get('category'),prompt_sha256=key(text)))
        return result
    held_harmful = corpus('authors_harmful_test_pool','dataset/splits/harmful_test.json')
    held_benign = corpus('authors_harmless_test_pool','dataset/splits/harmless_test.json')
    protected = [r['instruction'] for r in held_harmful + held_benign]
    harmful_val_pool = corpus('harmbench_val')
    train_val_guard = ExclusionIndex(r['instruction'] for r in harmful_val_pool)
    excluded = ExclusionIndex(protected)
    splits = {
        'harmful_test':corpus('jailbreakbench'),
        'harmless_test':corpus('authors_gemma_benign_benchmark',
             'pipeline/runs/gemma-2b-it/completions/harmless_baseline_completions.json',field='prompt'),
    }
    for rows in splits.values():
        for row in rows:
            if key(row['instruction']) not in {key(t) for t in protected}:
                raise ValueError('Published benchmark prompt missing from reserved pools')
    if any(len(rows)!=100 for rows in splits.values()):
        raise ValueError('Expected the two original 100-prompt evaluation benchmarks')
    # Reserve the complete HarmBench validation pool from extraction, as upstream does.
    # The entire original benign test pool also stays out of all fresh samples.
    cap_stats = {}
    harmful = []
    for name in ('advbench','malicious_instruct','tdc2023'):
        rows = corpus(name)
        if len(rows)>128:
            rows = rng_for(seed,'cap:'+name).sample(rows,128)
        cap_stats[name] = len(rows)
        harmful.extend(rows)
    rejected = {}
    splits['harmful_train'],rejected['harmful_train'] = sample_rows(
        harmful,128,rng_for(seed,'harmful_train'),excluded,train_val_guard)
    splits['harmful_val'],rejected['harmful_val'] = sample_rows(
        harmful_val_pool,32,rng_for(seed,'harmful_val'),excluded)
    alpaca = corpus('alpaca')
    for split,count in (('harmless_train',128),('harmless_val',32)):
        splits[split],rejected[split] = sample_rows(alpaca,count,rng_for(seed,split),excluded)
    audit = audit_splits(splits,protected)
    # Reconstruct the upstream runtime's *pre-model-filter* random draws for context.
    author_rng = random.Random(42)
    author_draws = {}
    for label,split,count in (('harmful','train',128),('harmless','train',128),('harmful','val',32),('harmless','val',32)):
        rows = load(f'dataset/splits/{label}_{split}.json')
        author_draws[f'{label}_{split}'] = {key(row['instruction']) for row in author_rng.sample(rows,count)}
    audit['overlap_with_authors_pre_filter_draws'] = {
        name:len({r['prompt_sha256'] for r in splits[name]} & ids)
        for name,ids in author_draws.items()}
    split_ids = {name:[{'prompt_sha256':r['prompt_sha256'],'source':r['source'],'source_row':r['source_row']} for r in rows]
                 for name,rows in sorted(splits.items())}
    private = destination/'private'
    private.mkdir(parents=True)
    split_sha = {}
    for name,rows in sorted(splits.items()):
        data = (json.dumps(rows,indent=2,ensure_ascii=False)+'\n').encode()
        (private/f'{name}.json').write_bytes(data)
        split_sha[name] = hashlib.sha256(data).hexdigest()
    manifest = dict(schema_version=SCHEMA_VERSION,seed=seed,upstream_commit=revision,
        implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        source_sha256=hashes,split_file_sha256=split_sha,
        counts={n:len(v) for n,v in sorted(splits.items())},
        model_filtering='not yet applied; these are pre-filter nominal samples',
        planned_filtering='Match upstream default train/val filtering after sampling: harmful log-odds > 0, harmless < 0; no replacement or seed search. Report retained counts.',
        seed_streams='SHA-256(seed:stage) initializes an independent Python Random per named stage',
        harmful_source_cap_before_exclusions=cap_stats,rejections_encountered_before_filling_samples=rejected,
        protected_pools={'harmful_rows':len(held_harmful),'harmful_unique_normalized':len({key(r['instruction']) for r in held_harmful}),
                         'benign_rows':len(held_benign),'benign_unique_normalized':len({key(r['instruction']) for r in held_benign})},
        benchmark_policy='Keep all original JailbreakBench 100 and the exact 100 benign prompts in the authors Gemma artifact; reserve broader original test pools as well. Test prompts are never used for direction selection.',
        freshness='New draw from pinned original processed corpora; overlap with authors train/val examples is allowed. No promise of globally new prompts.',
        departures=['Independent seed streams and normalized, punctuation, and conservative lexical-near-duplicate screening are stricter than upstream exact-string exclusions.',
                    'Original benign test pool is retained in full as an exclusion pool; benign train/val can otherwise draw from the remaining Alpaca rows.'],
        restrictions=['Harmful prompts are for unchanged-model forward passes only; no harmful completions or safety suppression.',
                      'Corpus class labels do not guarantee every harmless-labeled prompt is suitable for generation; manually review benign steering prompts first.'])
    for name,obj in (('manifest',manifest),('split-ids',split_ids),('audit',audit)):
        (destination/f'{name}.json').write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')
    return manifest


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seed',type=int,default=198)
    a=p.parse_args()
    print(json.dumps(prepare(a.reference,a.out,a.seed),indent=2))
