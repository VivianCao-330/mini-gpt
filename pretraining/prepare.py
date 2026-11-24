"""Pinned FineWeb-Edu -> train-only BPE sample -> immutable token shards.

Never calls a library tokenizer. Downloads remain on the training machine.
Run stages in order: sample, tokenizer, encode. A failed stage uses a new output
directory; existing immutable data is never overwritten.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import sqlite3
import time
import unicodedata
import urllib.request

from dataset.token_cache import ShardWriter, digest, write_json
from tokenization.tokenizer import (
    BPEEncoder,
    PATTERN,
    get_special_tokens,
    load_tokenizer,
    save_tokenizer,
    train_bpe_from_iterator,
)

DATASET = 'HuggingFaceFW/fineweb-edu'
DEFAULT_SUBSET = 'sample-10BT'
DEFAULT_PARQUET_DIR = 'sample/10BT'
DEFAULT_SEED = 42
DEFAULT_SHUFFLE_BUFFER = 10_000
DEFAULT_SHARD_TOKENS = 50_000_000
DEFAULT_PILOT_TRAIN_TOKENS = 100_000_000
DEFAULT_PILOT_VALIDATION_TOKENS = 100_000

# This is the historical intersection rule, not a 2% validation split.
# Keep its behavior stable for reproducible preparation; describe its rates
# separately from the independently capped train/validation token budgets.
SPLIT_METADATA = dict(
    split_rule='content_and_url_hash_intersection_threshold_2_of_100_v1',
    split_hash_threshold_fraction=0.02,
    expected_input_document_fractions_under_independent_hashes=dict(
        validation=0.0004, train=0.9604, excluded=0.0392,
    ),
    split_rate_note='Expected document fractions before deduplication and token caps; not measured token proportions',
)


def text_hash(text):
    canonical = ' '.join(unicodedata.normalize('NFC', text).split())
    return hashlib.sha256(canonical.encode()).hexdigest()


def document_split(row):
    content = text_hash(row['text'])
    url = str(row.get('url') or row.get('id') or content)
    group = hashlib.sha256(url.encode()).hexdigest()
    a, b = int(content[:8], 16) % 100, int(group[:8], 16) % 100
    # Both content and URL independently agree on the partition. This excludes
    # conflicting rows so neither repeated URLs nor identical text cross splits.
    split = 'validation' if a < 2 and b < 2 else 'train' if a >= 2 and b >= 2 else None
    return split, content


def source(config):
    from datasets import load_dataset

    dataset = config.get('dataset', DATASET)
    seed = config.get('seed', DEFAULT_SEED)
    buffer_size = config.get('shuffle_buffer', DEFAULT_SHUFFLE_BUFFER)
    return load_dataset(
        dataset,
        name=config['subset'],
        revision=config['revision'],
        split='train',
        streaming=True,
    ).shuffle(seed=seed, buffer_size=buffer_size)


def _download_verified_parquet(endpoint, dataset, revision, entry, cache):
    path = cache / Path(entry.path).name
    url = f'{endpoint}/datasets/{dataset}/resolve/{revision}/{entry.path}'
    expected = (
        entry.lfs.get('sha256')
        if isinstance(entry.lfs, dict)
        else getattr(entry.lfs, 'sha256', None)
    )
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=120) as response, path.open('wb') as out:
                while block := response.read(8 * 1024 * 1024):
                    out.write(block)
            sha = digest(path)
            if path.stat().st_size != entry.size or (expected and sha != expected):
                raise ValueError('Source parquet hash/size mismatch')
            return path, sha
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def local_parquet_source(config, root):
    """Read one verified source shard at a time without Arrow remote I/O threads.

    Remote streaming completed the sample but crashed in Arrow teardown. Local
    read batches use_threads=False; a single reconstructible cache file bounds
    disk usage. File SHA-256s remain in the provenance log after cache eviction.
    """
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi

    dataset = config.get('dataset', DATASET)
    parquet_dir = config.get('parquet_dir', DEFAULT_PARQUET_DIR)
    seed = config.get('seed', DEFAULT_SEED)
    buffer_size = config.get('shuffle_buffer', DEFAULT_SHUFFLE_BUFFER)
    endpoint = os.environ.get('HF_ENDPOINT', 'https://huggingface.co').rstrip('/')
    entries = [
        e
        for e in HfApi().list_repo_tree(
            dataset,
            path_in_repo=parquet_dir,
            revision=config['revision'],
            repo_type='dataset',
        )
        if e.path.endswith('.parquet')
    ]
    rng = random.Random(seed)
    rng.shuffle(entries)
    cache = root / 'parquet_cache'
    cache.mkdir(exist_ok=True)
    buffer = []
    for entry in entries:
        path, sha = _download_verified_parquet(endpoint, dataset, config['revision'], entry, cache)
        with (root / 'source_files.jsonl').open('a') as provenance:
            provenance.write(
                json.dumps(
                    dict(
                        path=entry.path,
                        sha256=sha,
                        revision=config['revision'],
                        bytes=path.stat().st_size,
                    )
                )
                + '\n'
            )
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=256, columns=['text', 'id', 'url'], use_threads=False):
            for row in batch.to_pylist():
                if len(buffer) < buffer_size:
                    buffer.append(row)
                else:
                    i = rng.randrange(len(buffer))
                    yield buffer[i]
                    buffer[i] = row
        parquet.close()
        # This is a verified, reproducible download cache, never unique output.
        path.unlink()
    rng.shuffle(buffer)
    yield from buffer


def unique_rows(rows, database):
    connection = sqlite3.connect(database)
    connection.execute('CREATE TABLE seen (hash TEXT PRIMARY KEY)')
    for number, row in enumerate(rows):
        text = row['text']
        if not text.strip() or len(text.encode()) > 2_000_000:
            continue
        split, content = document_split(row)
        if split is None:
            continue
        cursor = connection.execute('INSERT OR IGNORE INTO seen VALUES (?)', (content,))
        if cursor.rowcount:
            yield dict(text=text, split=split, sha256=content, id=row.get('id'), url=row.get('url'))
        if number % 10000 == 0:
            connection.commit()
    connection.commit()
    connection.close()


def sample(
    root,
    sample_bytes,
    *,
    dataset=DATASET,
    subset=DEFAULT_SUBSET,
    parquet_dir=DEFAULT_PARQUET_DIR,
    seed=DEFAULT_SEED,
    shuffle_buffer=DEFAULT_SHUFFLE_BUFFER,
):
    from huggingface_hub import HfApi

    root.mkdir(parents=True, exist_ok=False)
    revision = HfApi().dataset_info(dataset).sha
    config = dict(
        dataset=dataset,
        subset=subset,
        parquet_dir=parquet_dir,
        revision=revision,
        seed=seed,
        shuffle_buffer=shuffle_buffer,
        tokenizer_sample_target_bytes=sample_bytes,
        **SPLIT_METADATA,
        dedup='NFC/whitespace-normalized exact text; no additional near-dedup',
        dataset_card=f'https://huggingface.co/datasets/{dataset}',
    )
    write_json(root / 'source.json', config)
    count, size = 0, 0
    path = root / 'tokenizer_train.jsonl'
    with path.open('x') as out:
        for row in unique_rows(source(config), root / 'sample_seen.sqlite'):
            if row['split'] != 'train':
                continue
            out.write(json.dumps(row, ensure_ascii=False) + '\n')
            size += len(row['text'].encode())
            count += 1
            if count % 10000 == 0:
                print(json.dumps(dict(stage='sample', documents=count, text_bytes=size)), flush=True)
            if size >= sample_bytes:
                break
    if size < sample_bytes:
        raise RuntimeError('Source exhausted before tokenizer sample target')
    write_json(
        root / 'sample.json',
        dict(status='completed', documents=count, text_bytes=size, sha256=digest(path), source=config),
    )


def train_tokenizer(root, vocab_size):
    if (root / 'tokenizer.json').exists() or (root / 'merges.pkl').exists():
        raise FileExistsError('Tokenizer already exists')
    sample_info = json.loads((root / 'sample.json').read_text())
    path = root / 'tokenizer_train.jsonl'
    if digest(path) != sample_info['sha256']:
        raise ValueError('Tokenizer sample changed')
    started = time.monotonic()
    with path.open() as stream:
        documents = (json.loads(line)['text'] for line in stream)
        merges = train_bpe_from_iterator(
            documents,
            vocab_size - 1,
            progress=lambda done, total: (
                print(
                    json.dumps(
                        dict(stage='tokenizer', merges=done, target=total, seconds=time.monotonic() - started)
                    ),
                    flush=True,
                )
                if done % 256 == 0
                else None
            ),
        )
    if len(merges) + 257 != vocab_size:
        raise RuntimeError('Sample cannot fill requested vocabulary')
    save_tokenizer(merges, root / 'merges.pkl')
    import tokenization.tokenizer as tokenizer

    write_json(
        root / 'tokenizer.json',
        dict(
            status='completed',
            vocab_size=vocab_size,
            eos_id=vocab_size - 1,
            merges_sha256=digest(root / 'merges.pkl'),
            implementation_sha256=digest(tokenizer.__file__),
            pattern=PATTERN,
            sample=sample_info,
            seconds=time.monotonic() - started,
        ),
    )


_encoder = None
_eos = None


def worker_init(path, cache_size=8192, max_chunk_bytes=256):
    global _encoder, _eos
    merges = load_tokenizer(path)
    # 一个工作进程只初始化一次，后续文档复用这个有界缓存。
    _encoder = BPEEncoder(merges, cache_size=cache_size, max_chunk_bytes=max_chunk_bytes)
    _eos = get_special_tokens(merges)['<|endoftext|>']


def encode_document(row):
    return row['split'], _encoder.encode(row['text']) + [_eos]


def encode_corpus(
    root,
    target,
    workers,
    validation_target,
    *,
    cache_size=8192,
    max_chunk_bytes=256,
    shard_tokens=DEFAULT_SHARD_TOKENS,
    pilot_train_tokens=DEFAULT_PILOT_TRAIN_TOKENS,
    pilot_validation_tokens=DEFAULT_PILOT_VALIDATION_TOKENS,
):
    config = json.loads((root / 'source.json').read_text())
    token_info = json.loads((root / 'tokenizer.json').read_text())
    if digest(root / 'merges.pkl') != token_info['merges_sha256']:
        raise ValueError('Tokenizer hash changed')
    output = root / 'tokens'
    output.mkdir(exist_ok=False)
    writers = {split: ShardWriter(output, split, shard_tokens=shard_tokens) for split in ('train', 'validation')}
    rows = unique_rows(local_parquet_source(config, root), root / 'encode_seen.sqlite')
    metadata = dict(
        status='completed',
        dtype='uint16-le',
        tokenizer=token_info,
        source=dict(config, encoding_reader='verified_local_parquet_single_file_cache'),
        document_separator=token_info['eos_id'],
        attention_across_documents=True,
        note='Packed text with EOS; no loss masking or document-isolated attention.',
    )
    pilot_written = False
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=worker_init,
        initargs=(str(root / 'merges.pkl'), cache_size, max_chunk_bytes),
    ) as pool:
        while True:
            batch = list(itertools.islice(rows, 256))
            if not batch:
                raise RuntimeError('Source exhausted before target')
            for split, ids in pool.map(encode_document, batch, chunksize=8):
                writer = writers[split]
                limit = target if split == 'train' else validation_target
                if writer.total < limit:
                    writer.append(ids[:limit - writer.total])
            totals = {s: w.total for s, w in writers.items()}
            write_json(root / 'encoding_progress.json', dict(status='running', tokens=totals))
            if (
                not pilot_written
                and pilot_train_tokens > 0
                and totals['train'] >= pilot_train_tokens
                and totals['validation'] >= pilot_validation_tokens
            ):
                for writer in writers.values():
                    writer.flush()
                write_json(
                    output / 'pilot.json',
                    dict(metadata, splits={s: list(w.shards) for s, w in writers.items()}),
                )
                pilot_written = True
                print('Pilot token manifest ready', flush=True)
            if totals['train'] >= target and totals['validation'] >= validation_target:
                break
    for writer in writers.values():
        writer.flush()
    write_json(output / 'manifest.json', dict(metadata, splits={s: w.shards for s, w in writers.items()}))
    write_json(root / 'encoding_progress.json', dict(status='completed', tokens=totals))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['sample', 'tokenizer', 'encode'])
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--dataset', default=DATASET)
    p.add_argument('--subset', default=DEFAULT_SUBSET)
    p.add_argument('--parquet-dir', default=DEFAULT_PARQUET_DIR)
    p.add_argument('--seed', type=int, default=DEFAULT_SEED)
    p.add_argument('--shuffle-buffer', type=int, default=DEFAULT_SHUFFLE_BUFFER)
    p.add_argument('--sample-bytes', type=int, default=500_000_000)
    p.add_argument('--vocab-size', type=int, default=16384)
    p.add_argument('--train-tokens', type=int, default=6_000_000_001)
    p.add_argument('--validation-tokens', type=int, default=1_000_000)
    p.add_argument('--shard-tokens', type=int, default=DEFAULT_SHARD_TOKENS)
    p.add_argument('--pilot-train-tokens', type=int, default=DEFAULT_PILOT_TRAIN_TOKENS)
    p.add_argument('--pilot-validation-tokens', type=int, default=DEFAULT_PILOT_VALIDATION_TOKENS)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--encoding-cache-size', type=int, default=8192)
    p.add_argument('--encoding-cache-max-chunk-bytes', type=int, default=256)
    args = p.parse_args()
    if args.stage == 'sample':
        sample(
            args.root,
            args.sample_bytes,
            dataset=args.dataset,
            subset=args.subset,
            parquet_dir=args.parquet_dir,
            seed=args.seed,
            shuffle_buffer=args.shuffle_buffer,
        )
    elif args.stage == 'tokenizer':
        train_tokenizer(args.root, args.vocab_size)
    else:
        encode_corpus(
            args.root,
            args.train_tokens,
            args.workers,
            args.validation_tokens,
            cache_size=args.encoding_cache_size,
            max_chunk_bytes=args.encoding_cache_max_chunk_bytes,
            shard_tokens=args.shard_tokens,
            pilot_train_tokens=args.pilot_train_tokens,
            pilot_validation_tokens=args.pilot_validation_tokens,
        )


if __name__ == '__main__':
    main()
