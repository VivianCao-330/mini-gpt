"""Sample next-token windows from an in-memory tensor or mmap-backed shards."""
from collections import OrderedDict
import json
from pathlib import Path

import numpy as np
import torch

from .token_cache import digest


def batch(ids, c, rng, device):
    """Sample fixed-length sequences in parallel and return next-token targets."""

    T = c["context_length"]
    B = c["batch_size"]
    if any(type(value) is not int or value < 1 for value in (B, T)):
        raise ValueError("batch_size and context_length must be positive integers")
    if ids.ndim != 1 or len(ids) <= T:
        raise ValueError("Expected a 1D token stream longer than context_length")

    starts = torch.randint(
        len(ids) - T,
        (B,),
        generator=rng,
    ).to(ids.device)
    positions = starts[:, None] + torch.arange(T + 1, device=ids.device)
    windows = ids[positions]
    x = windows[:, :-1].contiguous()
    y = windows[:, 1:].contiguous()

    return x.to(device), y.to(device)


class TokenStream:
    def __init__(self, manifest_path, split, context_length, seed=42, verify=True, *, sequential=False):
        self.path = Path(manifest_path)
        self.manifest = json.loads(self.path.read_text())
        self.manifest_sha256 = digest(self.path)
        if self.manifest['status'] != 'completed':
            raise ValueError('Data manifest is incomplete')
        self.shards = self.manifest['splits'][split]
        if not self.shards:
            raise ValueError(f'No {split} shards')
        self.ends = np.cumsum([s['tokens'] for s in self.shards])
        self.length, self.seed = context_length, seed
        self.cursor = 0
        self.windows = (int(self.ends[-1]) - 1) // context_length
        if self.windows < 1 and not sequential:
            raise ValueError('Corpus shorter than a sequence')
        self.maps = OrderedDict()
        self.epoch, self.order = None, None
        for shard in self.shards:
            path = self.path.parent / shard['path']
            if path.stat().st_size != shard['tokens'] * 2:
                raise ValueError(f'Invalid shard length: {path}')
            if verify and digest(path) != shard['sha256']:
                raise ValueError(f'Corrupt shard: {path}')

    @staticmethod
    def _close_memmap(mapped):
        mmap_obj = getattr(mapped, '_mmap', None)
        if mmap_obj is not None:
            mmap_obj.close()

    def close(self):
        while self.maps:
            _, mapped = self.maps.popitem(last=False)
            self._close_memmap(mapped)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def read(self, start, count):
        parts = []
        while count:
            i = int(np.searchsorted(self.ends, start, side='right'))
            offset = start - (int(self.ends[i - 1]) if i else 0)
            if i not in self.maps:
                if len(self.maps) >= 4:
                    _, old = self.maps.popitem(last=False)
                    self._close_memmap(old)
                self.maps[i] = np.memmap(self.path.parent / self.shards[i]['path'],
                                         mode='r', dtype='<u2')
            self.maps.move_to_end(i)
            amount = min(count, len(self.maps[i]) - offset)
            parts.append(np.array(self.maps[i][offset:offset + amount], dtype=np.int64))
            start += amount
            count -= amount
        return np.concatenate(parts)

    def batch(self, batch_size):
        if self.windows < 1:
            raise ValueError('Corpus shorter than a sequence')
        rows = []
        for _ in range(batch_size):
            epoch, index = divmod(self.cursor, self.windows)
            if epoch != self.epoch:
                self.order = np.random.default_rng(self.seed + epoch).permutation(self.windows)
                self.epoch = epoch
            start = int(self.order[index]) * self.length
            rows.append(self.read(start, self.length + 1))
            self.cursor += 1
        values = torch.from_numpy(np.stack(rows))
        return values[:, :-1].contiguous(), values[:, 1:].contiguous()

    def state_dict(self):
        return dict(cursor=self.cursor, seed=self.seed, context_length=self.length,
                    manifest_sha256=self.manifest_sha256)

    def load_state_dict(self, state):
        expected = self.state_dict()
        if any(state[key] != expected[key] for key in expected if key != 'cursor'):
            raise ValueError('Sampler identity mismatch')
        self.cursor = state['cursor']
        self.epoch = None
