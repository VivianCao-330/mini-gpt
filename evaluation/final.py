"""Evaluate one selected checkpoint on an explicitly named immutable split."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from inference.loading import load_model, verify_tokenizer_hash
from utils.io import atomic_write_json, sha256_file as sha256


def write(path, value):
    atomic_write_json(path, value, ensure_ascii=False)


def clean_windows(rows, documents, token_count):
    """Reject a window when any input OR target token belongs to an excluded doc."""
    excluded = np.zeros(token_count, dtype=bool)
    for doc in documents:
        if doc['exclude_from_screened_subset']:
            excluded[doc['start']:doc['stop']] = True
    prefix = np.concatenate(([0], np.cumsum(excluded, dtype=np.int64)))
    return [r for r in rows if prefix[r['offset'] + r['count'] + 1] == prefix[r['offset']]]


def score(rows):
    count = sum(r['count'] for r in rows)
    ce = sum(r['nll_sum'] for r in rows) / count if count else None
    return dict(
        tokens=count,
        windows=len(rows),
        ce=ce,
        perplexity=math.exp(ce) if ce is not None else None,
    )


def evaluate(model, stream, context):
    total = int(stream.ends[-1])
    nll, targets = 0.0, 0
    device = next(model.parameters()).device
    with torch.inference_mode():
        for start in range(0, total - 1, context):
            length = min(context, total - 1 - start)
            ids = torch.from_numpy(stream.read(start, length + 1)).long().to(device)
            logits = model(ids[:-1].unsqueeze(0))
            nll += F.cross_entropy(logits.float().flatten(0, 1), ids[1:], reduction='sum').item()
            targets += length
    if not targets:
        raise ValueError('Evaluation split contains no next-token targets')
    return dict(cross_entropy=nll / targets, targets=targets, total_nll=nll)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--split', choices=['validation', 'test'], required=True)
    p.add_argument(
        '--architecture',
        choices=['auto', 'gpt', 'modern', 'research', 'frequency', 'pretraining'],
        default='auto',
    )
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--context-length', type=int)
    p.add_argument('--device', default='cpu', choices=['cpu', 'cuda', 'mps'])
    a = p.parse_args()
    manifest = json.loads(a.manifest.read_text())
    if a.split not in manifest['splits']:
        p.error(f'Manifest has no {a.split!r} split. Supply an independently prepared split manifest.')
    if a.output.exists():
        p.error('Output already exists; choose a new report path')
    model, config, vocab_size, architecture = load_model(a.checkpoint, architecture=a.architecture, device=a.device)
    if manifest['tokenizer']['vocab_size'] != vocab_size:
        p.error('Data/checkpoint vocabulary mismatch')
    tokenizer_hash = manifest['tokenizer'].get('merges_sha256') or manifest['tokenizer'].get('sha256')
    verify_tokenizer_hash(config['tokenizer_sha256'], tokenizer_hash)
    context = a.context_length or config.get('context_length')
    if context is None or context < 1:
        p.error('Supply a positive context-length')
    from dataset.language_model_loader import TokenStream

    with TokenStream(a.manifest, a.split, context, 0, verify=True, sequential=True) as stream:
        result = dict(
            evaluate(model, stream, context),
            split=a.split,
            checkpoint_sha256=sha256(a.checkpoint),
            data_sha256=sha256(a.manifest),
            architecture=architecture,
            context_length=context,
            precision='float32',
            device=a.device,
            tokenizer_sha256_verified=bool(config['tokenizer_sha256']),
        )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('x') as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
