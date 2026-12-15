"""Learner-owned kernel entry point, independent of GPT architecture."""
import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

#HI this is just a placeholder since I haven't completed it, sorry!
def attention(q, k, v, *, attn_mask=None, is_causal=False):
    """Q/K/V [B,H,T,D], including noncontiguous views; return [B,H,T_query,D].

    KV heads have already been expanded for GQA. Scale is 1/sqrt(D), dropout
    is zero, and Q/K/V require gradients. Boolean mask True means allowed.
    is_causal=True denotes square causal attention without an explicit mask.
    Implement supported shapes/masks here and reject unsupported cases.
    """
    raise NotImplementedError('Implement kernels.triton_attention.attention; use manual or sdpa meanwhile.')
