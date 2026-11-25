"""Write immutable uint16 token shards and publish their integrity metadata."""
from pathlib import Path

import numpy as np

from utils.io import atomic_write_json as write_json, sha256_file as digest

__all__ = ['ShardWriter', 'digest', 'write_json']


class ShardWriter:
    def __init__(self, root, split, shard_tokens=50_000_000):
        self.root, self.split, self.capacity = Path(root), split, shard_tokens
        self.root.mkdir(parents=True, exist_ok=True)
        self.buffer = []
        self.buffer_count = 0
        self.total = 0
        self.shards = []

    def append(self, values):
        array = np.asarray(values)
        if array.size and (array.min() < 0 or array.max() >= 65536):
            raise ValueError('Token out of uint16 range')
        array = array.astype('<u2')
        while len(array):
            amount = min(len(array), self.capacity - self.buffer_count)
            self.buffer.append(array[:amount])
            self.buffer_count += amount
            self.total += amount
            array = array[amount:]
            if self.buffer_count == self.capacity:
                self.flush()

    def flush(self):
        if not self.buffer_count:
            return
        path = self.root / f'{self.split}-{len(self.shards):05d}.bin'
        with path.open('xb') as stream:
            for part in self.buffer:
                stream.write(part.tobytes())
        self.shards.append(dict(path=path.name, tokens=self.buffer_count, sha256=digest(path)))
        self.buffer, self.buffer_count = [], 0
