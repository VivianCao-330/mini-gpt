import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import torch
from model import CausalSelfAttention

# Test 1: GQA output shape
attention = CausalSelfAttention(
    d_model=384,
    n_heads=6,
    n_kv_heads=2
)

x = torch.randn(2, 8, 384, requires_grad=True)

y = attention(x)

assert y.shape == (2, 8, 384)

# Test 2: Backpropagation
loss = y.square().mean()
loss.backward()

assert attention.W_q.weight.grad is not None
assert attention.W_k.weight.grad is not None
assert attention.W_v.weight.grad is not None
assert x.grad is not None

# Test 3: Projection dimensions
assert attention.W_q.weight.shape == (384, 384)
assert attention.W_k.weight.shape == (128, 384)
assert attention.W_v.weight.shape == (128, 384)

print("GQA shape and gradient tests passed!")