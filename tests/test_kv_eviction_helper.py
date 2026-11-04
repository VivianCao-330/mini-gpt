import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import torch
from generate import evict_kv

K = torch.randn(1, 2, 6, 8)
V = torch.randn(1, 2, 6, 8)

cache = {
    "k": K,
    "v": V,
    "start_position": 0,
    "next_position": 6
}

reduced = evict_kv(cache, window_size=3)

assert reduced["k"].shape == (1, 2, 2, 8)
assert reduced["v"].shape == (1, 2, 2, 8)

assert reduced["start_position"] == 4
assert reduced["next_position"] == 6

assert torch.equal(reduced["k"], K[:, :, 4:6, :])
assert torch.equal(reduced["v"], V[:, :, 4:6, :])

print("KV eviction helper test passed!")