"""Bounded lexical overlap audit against all immutable training token shards.

Uses exact document hashes and 64-bit rolling 13-token shingles. Candidate
counts are distinct shingles per train/validation document pair, not repeated
boilerplate occurrences. Positive threshold decisions are verified using the
actual token tuples, so hash collisions cannot create an exclusion.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from utils.io import atomic_write_json as write, sha256_file

BASE = 1000003
MASK = (1 << 64) - 1
_powers = None
_inverse = None


def shingles(values, k=13):
    global _powers, _inverse
    n = len(values)
    if n < k:
        return np.empty(0, dtype=np.uint64)
    if _powers is None or len(_powers) < n:
        _powers = np.full(n, BASE, dtype=np.uint64)
        _powers[0] = 1
        _powers = np.multiply.accumulate(_powers, dtype=np.uint64)
        _inverse = np.full(n, pow(BASE, -1, 1 << 64), dtype=np.uint64)
        _inverse[0] = 1
        _inverse = np.multiply.accumulate(_inverse, dtype=np.uint64)
    prefix = np.empty(n + 1, dtype=np.uint64)
    prefix[0] = 0
    prefix[1:] = np.cumsum((np.asarray(values, dtype=np.uint64) + 1) * _powers[:n], dtype=np.uint64)
    return (prefix[k:] - prefix[:-k]) * _inverse[:n - k + 1]


def documents(values, eos):
    ends = np.flatnonzero(values == eos)
    start = 0
    for end in ends:
        yield start, int(end), int(end) + 1, False
        start = int(end) + 1
    if start < len(values):
        yield start, len(values), len(values), True


def token_chunks(manifest, root, split, target=1_000_000):
    """Chunks end at document boundaries, including boundaries across shards."""
    carry = np.empty(0, dtype='<u2')
    eos = manifest['document_separator']
    for shard in manifest['splits'][split]:
        path = root / shard['path']
        if path.stat().st_size != shard['tokens'] * 2:
            raise ValueError(path)
        h = hashlib.sha256()
        with path.open('rb') as f:
            while block := f.read(target * 2):
                h.update(block)
                new = np.frombuffer(block, dtype='<u2')
                combined = np.concatenate((carry, new)) if len(carry) else new
                boundaries = np.flatnonzero(combined == eos)
                if len(boundaries):
                    stop = int(boundaries[-1]) + 1
                    yield combined[:stop]
                    carry = combined[stop:].copy()
                else:
                    carry = combined.copy()
        if h.hexdigest() != shard['sha256']:
            raise ValueError('Shard hash mismatch: ' + str(path))
    if len(carry):
        yield carry


class OverlapIndex:
    def __init__(self, validation, eos, k=13, minimum=32, threshold=0.5, max_df=8):
        self.validation = validation
        self.eos = eos
        self.k = k
        self.minimum = minimum
        self.threshold = threshold
        self.docs = []
        hashes = []
        owners = []
        self.exact = {}
        for i, (start, end, stop, partial) in enumerate(documents(validation, eos)):
            body = validation[start:end]
            unique = np.unique(shingles(body, k))
            key = hashlib.sha256(body.tobytes()).hexdigest()
            self.exact.setdefault(key, []).append(i)
            self.docs.append(
                dict(
                    id=i,
                    start=start,
                    body_end=end,
                    stop=stop,
                    tokens=end - start,
                    partial_last_document=partial,
                    distinct_shingles=len(unique),
                    exact_hash=key,
                )
            )
            hashes.extend(unique.tolist())
            owners.extend([i] * len(unique))
        order = np.argsort(np.asarray(hashes, dtype=np.uint64), kind='stable')
        hashes = np.asarray(hashes, dtype=np.uint64)[order]
        owners = np.asarray(owners, dtype=np.int64)[order]
        _, _, counts = np.unique(hashes, return_index=True, return_counts=True)
        keep = np.repeat(counts <= max_df, counts)
        self.hashes = hashes[keep]
        self.owners = owners[keep]
        self.unique = np.unique(self.hashes)
        self.bloom = np.zeros(1 << 25, dtype=np.bool_)
        self.bloom[(self.unique & np.uint64((1 << 25) - 1)).astype(np.int64)] = True
        self.bloom[((self.unique >> np.uint64(25)) & np.uint64((1 << 25) - 1)).astype(np.int64)] = True
        self.indexed_counts = np.bincount(self.owners, minlength=len(self.docs))
        self.common_shingles_omitted = int((counts > max_df).sum())
        self.results = {}

    def scan(self, chunk, offset, source):
        results = self.results.setdefault(
            source,
            [
                dict(
                    exact_matches=0,
                    best_shared=0,
                    best=None,
                    confirmed_overlap=False,
                    verified_containment=0.0,
                )
                for _ in self.docs
            ],
        )
        docs = list(documents(chunk, self.eos))
        starts = np.array([x[0] for x in docs])
        ends = np.array([x[1] for x in docs])
        # Verify exact byte matches, including short documents; empty documents are ignored.
        for start, end, _stop, _partial in docs:
            body = chunk[start:end]
            if not len(body):
                continue
            key = hashlib.sha256(body.tobytes()).hexdigest()
            for owner in self.exact.get(key, []):
                target = self.docs[owner]
                original = self.validation[target['start']:target['body_end']]
                if np.array_equal(body, original):
                    results[owner]['exact_matches'] += 1
                    results[owner]['exact_example'] = dict(offset=offset + start, tokens=end - start)
        h = shingles(chunk, self.k)
        if not len(h) or not len(self.hashes):
            return len(docs)
        mask = self.bloom[(h & np.uint64((1 << 25) - 1)).astype(np.int64)]
        mask &= self.bloom[((h >> np.uint64(25)) & np.uint64((1 << 25) - 1)).astype(np.int64)]
        prefix = np.empty(len(chunk) + 1, dtype=np.int64)
        prefix[0] = 0
        prefix[1:] = np.cumsum(chunk == self.eos)
        mask &= prefix[self.k:] == prefix[:-self.k]
        positions = np.flatnonzero(mask)
        selected = h[positions]
        left = np.searchsorted(self.hashes, selected, side='left')
        right = np.searchsorted(self.hashes, selected, side='right')
        valid = right > left
        positions = positions[valid]
        left = left[valid]
        right = right[valid]
        if not len(positions):
            return len(docs)
        multiplicity = right - left
        match_idx = (
            np.repeat(left, multiplicity)
            + np.arange(int(multiplicity.sum()))
            - np.repeat(np.cumsum(multiplicity) - multiplicity, multiplicity)
        )
        doc_ids = np.searchsorted(ends, np.repeat(positions, multiplicity), side='right')
        # Duplicate appearances of one shingle within a document count once.
        unique_pairs = np.unique(np.stack((doc_ids, match_idx), axis=1), axis=0)
        pairs = unique_pairs[:, 0] * len(self.docs) + self.owners[unique_pairs[:, 1]]
        pairs, shared = np.unique(pairs, return_counts=True)
        for pair, count in zip(pairs, shared):
            train_id, owner = divmod(int(pair), len(self.docs))
            result = results[owner]
            count = int(count)
            target = self.docs[owner]
            if count > result['best_shared']:
                result['best_shared'] = count
                result['best'] = dict(
                    offset=offset + int(starts[train_id]),
                    tokens=int(ends[train_id] - starts[train_id]),
                    shingle_containment=count / max(1, target['distinct_shingles']),
                )
            if (
                not result['confirmed_overlap']
                and count >= self.minimum
                and count / max(1, target['distinct_shingles']) >= self.threshold
            ):
                # Exact tuple-set comparison confirms a proposed near-duplicate.
                body = chunk[int(starts[train_id]):int(ends[train_id])]
                original = self.validation[target['start']:target['body_end']]
                a = {tuple(body[i:i + self.k]) for i in range(max(0, len(body) - self.k + 1))}
                b = {tuple(original[i:i + self.k]) for i in range(max(0, len(original) - self.k + 1))}
                overlap = len(a & b)
                containment = overlap / max(1, len(b))
                if overlap >= self.minimum and containment >= self.threshold:
                    result.update(
                        confirmed_overlap=True,
                        verified_containment=containment,
                        verified_shared=overlap,
                        verified_example=dict(offset=offset + int(starts[train_id]), tokens=len(body)),
                    )
        return len(docs)


def main():
    p = argparse.ArgumentParser()
    source_group = p.add_mutually_exclusive_group(required=True)
    source_group.add_argument('--manifest', type=Path, help='Path to token manifest.json')
    source_group.add_argument('--root', type=Path, help='Legacy root containing data/tokens/manifest.json')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--protocol', type=Path, required=True)
    a = p.parse_args()
    mpath = a.manifest if a.manifest is not None else a.root / 'data/tokens/manifest.json'
    manifest = json.loads(mpath.read_text())
    pconf = json.loads(a.protocol.read_text())['duplicate_audit']
    val = np.concatenate(list(token_chunks(manifest, mpath.parent, 'validation')))
    index = OverlapIndex(
        val,
        manifest['document_separator'],
        pconf['shingle_tokens'],
        pconf['minimum_shared_shingles'],
        pconf['containment_threshold'],
        pconf['maximum_validation_document_frequency'],
    )
    offset = 0
    doc_count = 0
    start = time.monotonic()
    for i, chunk in enumerate(token_chunks(manifest, mpath.parent, 'train')):
        doc_count += index.scan(chunk, offset, 'training_pool')
        offset += len(chunk)
        if i % 50 == 0:
            status = dict(
                status='scanning',
                tokens_scanned=offset,
                documents_scanned=doc_count,
                elapsed_seconds=time.monotonic() - start,
            )
            write(a.output / 'overlap_status.json', status)
            print(json.dumps(status), flush=True)
    details = []
    for i, doc in enumerate(index.docs):
        result = index.results['training_pool'][i]
        sufficient = doc['tokens'] >= 64 and int(index.indexed_counts[i]) >= index.minimum
        excluded = bool(result['exact_matches'] or result['confirmed_overlap'] or not sufficient)
        details.append(
            dict(
                **doc,
                indexed_shingles=int(index.indexed_counts[i]),
                sufficient_near_duplicate_features=sufficient,
                training_pool=result,
                exclude_from_screened_subset=excluded,
            )
        )
    result = dict(
        status='completed',
        method=pconf,
        training_tokens_scanned=offset,
        training_documents_scanned=doc_count,
        validation_tokens=len(val),
        validation_documents=len(details),
        exact_match_documents=sum(bool(x['training_pool']['exact_matches']) for x in details),
        near_overlap_documents=sum(x['training_pool']['confirmed_overlap'] for x in details),
        insufficient_feature_documents=sum(not x['sufficient_near_duplicate_features'] for x in details),
        excluded_documents=sum(x['exclude_from_screened_subset'] for x in details),
        common_shingles_omitted=index.common_shingles_omitted,
        elapsed_seconds=time.monotonic() - start,
        manifest_sha256=sha256_file(mpath),
        source_files_verified=True,
        documents=details,
    )
    write(a.output / 'overlap.json', result)
    summary = {k: v for k, v in result.items() if k != 'documents'}
    write(a.output / 'overlap_status.json', summary)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
