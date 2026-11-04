import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import torch

T = 5
W = 3

positions = torch.arange(T)

distance = positions[:, None] - positions[None, :]

blocked = (distance < 0) | (distance >= W)

expected = torch.tensor([
    [False, True,  True,  True,  True ],
    [False, False, True,  True,  True ],
    [False, False, False, True,  True ],
    [True,  False, False, False, True ],
    [True,  True,  False, False, False]
])

assert torch.equal(blocked, expected)

print("Sliding-window mask test passed!")