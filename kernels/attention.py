"""Attention execution backends; model code owns positions, RoPE and KV caches."""
import torch
import torch.nn.functional as F


def attention(q, k, v, *, backend, attn_mask=None, is_causal=False, enable_gqa=False):
    """[B,H,T,D] -> [B,H,T,D]; boolean masks use True=allowed; dropout=0."""
    if backend == 'manual':
        if enable_gqa:
            repeats = q.shape[1] // k.shape[1]
            k = k.repeat_interleave(repeats, dim=1)
            v = v.repeat_interleave(repeats, dim=1)
        scores = q @ k.transpose(-2, -1) / q.shape[-1]**0.5
        if is_causal:
            attn_mask = torch.ones(q.shape[-2], k.shape[-2], device=q.device,
                                   dtype=torch.bool).tril()
        if attn_mask is not None:
            scores = scores.masked_fill(~attn_mask, float('-inf'))
        return scores.softmax(-1) @ v
    if backend in ('sdpa', 'flash'):
        from contextlib import nullcontext
        from torch.nn.attention import sdpa_kernel, SDPBackend
        context = sdpa_kernel(SDPBackend.FLASH_ATTENTION) if backend == 'flash' else nullcontext()
        with context:
            kwargs = dict(enable_gqa=True) if enable_gqa else {}
            return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask,
                                                  dropout_p=0.0, is_causal=is_causal, **kwargs)
    if backend == 'triton':
        from .triton_attention import attention as triton_attention
        return triton_attention(q, k, v, attn_mask=attn_mask, is_causal=is_causal)
    raise ValueError(f'Unknown attention_backend: {backend}')
