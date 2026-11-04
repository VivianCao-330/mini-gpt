"""Standalone modern Transformer; no dependency on model.py.

Fixed recipe: RMSNorm, QK normalization before RoPE, bias-free SwiGLU,
full causal attention and KV caching. Optional: MoE, MTP, GQA and tying.
State-dict names and forward returns remain compatible with the old recipe.
Use eval() + torch.inference_mode() and use_cache=True for generation.
For training, callers add weighted MoE auxiliary and MTP losses themselves.
d_ff is the reference FFN width; SwiGLU uses floor(2*d_ff/3).
Activation checkpointing applies to MTP blocks, as in the original API.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def _integer(name, value, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')


class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size, d_model):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(vocab_size, d_model) * 0.02)

    def forward(self, token_ids):
        return self.weight[token_ids]


class RMSNorm(nn.Module):
    def __init__(self, width, eps=1e-8):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x):
        rms = torch.sqrt(x.square().mean(dim=-1, keepdim=True) + self.eps)
        return self.gamma * (x / rms)


class RoPE(nn.Module):
    """Rotate adjacent feature pairs at their absolute sequence positions."""
    def __init__(self, head_dim, base=10000):
        super().__init__()
        _integer('head_dim', head_dim)
        if head_dim % 2:
            raise ValueError('RoPE requires an even head_dim')
        frequencies = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer('inv_freq', frequencies)

    def forward(self, x, position_offset=0):
        batch, heads, length, width = x.shape
        positions = torch.arange(length, device=x.device) + position_offset
        angles = positions[:, None] * self.inv_freq[None, :]
        pairs = x.reshape(batch, heads, length, width // 2, 2)
        first, second = pairs[..., 0], pairs[..., 1]
        rotated = torch.stack((first * angles.cos() - second * angles.sin(),
                               first * angles.sin() + second * angles.cos()), dim=-1)
        return rotated.reshape_as(x)


class CausalSelfAttention(nn.Module):
    """MHA or GQA; cache stores compact KV heads, before repetition."""
    def __init__(self, d_model, n_heads, n_kv_heads=None):
        super().__init__()
        _integer('d_model', d_model)
        _integer('n_heads', n_heads)
        n_kv_heads = n_heads if n_kv_heads is None else n_kv_heads
        _integer('n_kv_heads', n_kv_heads)
        if d_model % n_heads or (d_model // n_heads) % 2:
            raise ValueError('d_model must divide into even-width RoPE heads')
        if n_heads % n_kv_heads:
            raise ValueError('n_kv_heads must divide n_heads')
        self.n_heads, self.n_kv_heads = n_heads, n_kv_heads
        self.head_dim = d_model // n_heads
        self.n_rep = n_heads // n_kv_heads
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.W_v = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)
        self.rope = RoPE(self.head_dim)
        self.Q_norm = RMSNorm(self.head_dim)
        self.K_norm = RMSNorm(self.head_dim)

    def forward(self, x, past_kv=None, use_cache=False):
        batch, length, width = x.shape
        if past_kv is not None and not use_cache:
            raise ValueError('past_kv requires use_cache=True')
        q = self.W_q(x).reshape(batch, length, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.W_k(x).reshape(batch, length, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.W_v(x).reshape(batch, length, self.n_kv_heads, self.head_dim).transpose(1, 2)
        position = 0
        if past_kv is not None:
            old_k, old_v = past_kv['k'], past_kv['v']
            position = past_kv['next_position']
            if (old_k.ndim != 4 or old_k.shape != old_v.shape
                    or old_k.shape[:2] != (batch, self.n_kv_heads)
                    or old_k.shape[-1] != self.head_dim):
                raise ValueError('Incorrect KV cache shape')
            # Full attention requires the entire prefix, beginning at zero.
            if past_kv['start_position'] != 0 or position != old_k.shape[2]:
                raise ValueError('Cache must contain the complete prefix from position zero')
        q = self.rope(self.Q_norm(q), position)
        k = self.rope(self.K_norm(k), position)
        if past_kv is not None:
            k = torch.cat((old_k, k), dim=2)
            v = torch.cat((old_v, v), dim=2)
        new_cache = None
        if use_cache:
            new_cache = dict(k=k, v=v, start_position=0, next_position=position + length)
        # Repetition is only for attention, never for persistent cache storage.
        keys = k.repeat_interleave(self.n_rep, dim=1)
        values = v.repeat_interleave(self.n_rep, dim=1)
        scores = (q @ keys.transpose(-2, -1)) / math.sqrt(self.head_dim)
        query_positions = torch.arange(length, device=x.device) + position
        key_positions = torch.arange(k.shape[2], device=x.device)
        blocked = key_positions[None, :] > query_positions[:, None]
        weights = scores.masked_fill(blocked, float('-inf')).softmax(dim=-1)
        output = (weights @ values).transpose(1, 2).reshape(batch, length, width)
        output = self.W_o(output)
        return (output, new_cache) if use_cache else output


class SwiGLUFeedForward(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        hidden = (2 * d_ff) // 3
        _integer('SwiGLU hidden width', hidden)
        self.gate_proj = nn.Linear(d_model, hidden, bias=False)
        self.up_proj = nn.Linear(d_model, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MoEFeedForward(nn.Module):
    """Top-k routed SwiGLU experts plus always-on shared SwiGLU experts.

    Selected gates retain their full-softmax probabilities (no top-k
    renormalization). The auxiliary loss follows the original experiment.
    """
    def __init__(self, d_model, d_ff, num_selectable_experts=8,
                 num_shared_experts=1, top_k=2):
        super().__init__()
        _integer('num_selectable_experts', num_selectable_experts)
        _integer('num_shared_experts', num_shared_experts, 0)
        _integer('top_k', top_k)
        if top_k > num_selectable_experts:
            raise ValueError('top_k cannot exceed num_selectable_experts')
        self.num_selectable_experts = num_selectable_experts
        self.num_shared_experts = num_shared_experts
        self.top_k = top_k
        self.experts = nn.ModuleList([SwiGLUFeedForward(d_model, d_ff)
                                      for _ in range(num_selectable_experts)])
        self.shared_experts = nn.ModuleList([SwiGLUFeedForward(d_model, d_ff)
                                             for _ in range(num_shared_experts)])
        self.router = nn.Linear(d_model, num_selectable_experts, bias=False)
        self.router_stats = None

    def forward(self, x):
        flat = x.reshape(-1, x.shape[-1])
        logits = self.router(flat)
        indices = logits.topk(self.top_k, dim=-1).indices
        probabilities = logits.float().softmax(dim=-1)
        gates = probabilities.gather(-1, indices)
        slots = []
        for slot in range(self.top_k):
            output = torch.zeros_like(flat)
            for expert_id, expert in enumerate(self.experts):
                token_indices = torch.where(indices[:, slot] == expert_id)[0]
                if token_indices.numel() == 0:
                    continue
                selected = expert(flat[token_indices])
                gate = gates[token_indices, slot, None].to(selected.dtype)
                output.index_add_(0, token_indices, (selected * gate).to(output.dtype))
            slots.append(output)
        output = torch.stack(slots).sum(dim=0)
        for expert in self.shared_experts:
            output = output + expert(flat).to(output.dtype)
        assignments = F.one_hot(indices, self.num_selectable_experts).float()
        load = assignments.mean(dim=(0, 1))
        importance = probabilities.mean(dim=0)
        aux = self.num_selectable_experts * (importance * load.detach()).sum()
        self.router_stats = dict(num_tokens=flat.shape[0], top_k=self.top_k,
                                 expert_counts=assignments.sum(dim=(0, 1)).detach(),
                                 expert_load=load.detach(), expert_importance=importance.detach())
        return output.reshape_as(x), aux


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, n_kv_heads=None, use_moe=False,
                 num_selectable_experts=8, num_shared_experts=1, top_k=2):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attention = CausalSelfAttention(d_model, n_heads, n_kv_heads)
        self.norm2 = RMSNorm(d_model)
        self.use_moe = use_moe
        self.ffn = (MoEFeedForward(d_model, d_ff, num_selectable_experts,
                                  num_shared_experts, top_k) if use_moe
                    else SwiGLUFeedForward(d_model, d_ff))

    def forward(self, x, past_kv=None, use_cache=False):
        # Stable internal return shape keeps the model's branching small.
        attention = self.attention(self.norm1(x), past_kv, use_cache)
        attention, cache = attention if use_cache else (attention, None)
        x = x + attention
        ffn = self.ffn(self.norm2(x))
        ffn, aux = ffn if self.use_moe else (ffn, x.new_zeros((), dtype=torch.float32))
        return x + ffn, cache, aux


class ModernGPT(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, d_ff, n_layers, *,
                 n_kv_heads=None, tied_embedding=False, use_moe=False,
                 num_selectable_experts=8, num_shared_experts=1, top_k=2,
                 moe_aux_weight=0.01, mtp_block_num=0, mtp_weight=0.3,
                 use_checkpoint=False):
        super().__init__()
        for name, value in dict(vocab_size=vocab_size, d_model=d_model, n_heads=n_heads,
                                d_ff=d_ff, n_layers=n_layers).items():
            _integer(name, value)
        _integer('mtp_block_num', mtp_block_num, 0)
        for name, value in dict(moe_aux_weight=moe_aux_weight, mtp_weight=mtp_weight).items():
            if not math.isfinite(value) or value < 0:
                raise ValueError(f'{name} must be finite and nonnegative')
        self.use_moe, self.moe_aux_weight = use_moe, moe_aux_weight
        self.mtp_block_num, self.mtp_weight = mtp_block_num, mtp_weight
        self.use_checkpoint = use_checkpoint
        block_options = dict(d_model=d_model, n_heads=n_heads, d_ff=d_ff,
                             n_kv_heads=n_kv_heads, use_moe=use_moe,
                             num_selectable_experts=num_selectable_experts,
                             num_shared_experts=num_shared_experts, top_k=top_k)
        self.embedding = TokenEmbedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([TransformerBlock(**block_options) for _ in range(n_layers)])
        self.final_norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        if tied_embedding:
            self.lm_head.weight = self.embedding.weight
        self.mtp_hidden_norms = nn.ModuleList()
        self.mtp_token_norms = nn.ModuleList()
        self.mtp_hidden_proj = nn.ModuleList()
        self.mtp_token_proj = nn.ModuleList()
        self.mtp_blocks = nn.ModuleList()
        self.mtp_output_norms = nn.ModuleList()
        for _ in range(mtp_block_num):
            self.mtp_hidden_norms.append(RMSNorm(d_model))
            self.mtp_token_norms.append(RMSNorm(d_model))
            self.mtp_hidden_proj.append(nn.Linear(d_model, d_model, bias=False))
            self.mtp_token_proj.append(nn.Linear(d_model, d_model, bias=False))
            self.mtp_blocks.append(TransformerBlock(**block_options))
            self.mtp_output_norms.append(RMSNorm(d_model))

    def forward(self, token_ids, past_key_values=None, use_cache=False,
                return_mtp=False, full_tokens=None, return_aux_loss=False):
        if token_ids.ndim != 2 or min(token_ids.shape) < 1:
            raise ValueError('token_ids must have nonempty shape [B, T]')
        if use_cache and return_mtp:
            raise NotImplementedError('Chunked cached MTP forward is not implemented.')
        if past_key_values is not None and not use_cache:
            raise ValueError('past_key_values requires use_cache=True')
        caches = [None] * len(self.blocks) if past_key_values is None else past_key_values
        if len(caches) != len(self.blocks):
            raise ValueError('Incorrect number of layer caches')
        positions = [0 if c is None else c['next_position'] for c in caches]
        if len(set(positions)) != 1:
            raise ValueError('All layer caches must end at the same position')
        if return_mtp and self.mtp_block_num:
            batch, length = token_ids.shape
            if full_tokens is None or full_tokens.shape != (batch, length + 1):
                raise ValueError('full_tokens must have shape [B, T+1]')
            if not torch.equal(full_tokens[:, :-1], token_ids):
                raise ValueError('full_tokens[:, :-1] must match token_ids')
            if length <= self.mtp_block_num:
                raise ValueError('Not enough positions for MTP depth')
        x = self.embedding(token_ids)
        new_caches, aux_losses = [], []
        for block, cache in zip(self.blocks, caches):
            x, new_cache, aux = block(x, cache, use_cache)
            if use_cache:
                new_caches.append(new_cache)
            if return_aux_loss and self.use_moe:
                aux_losses.append(aux)
        x = self.final_norm(x)
        logits = self.lm_head(x)
        mtp_logits = []
        if return_mtp:
            h = x
            for i, block in enumerate(self.mtp_blocks):
                h = h[:, :-1, :]
                next_embedding = self.embedding(full_tokens[:, i + 1:-1])
                fused = (self.mtp_hidden_proj[i](self.mtp_hidden_norms[i](h))
                         + self.mtp_token_proj[i](self.mtp_token_norms[i](next_embedding)))
                if self.use_checkpoint and self.training:
                    h, _, aux = checkpoint(block, fused, use_reentrant=False)
                else:
                    h, _, aux = block(fused)
                if return_aux_loss and self.use_moe:
                    aux_losses.append(aux)
                mtp_logits.append(self.lm_head(self.mtp_output_norms[i](h)))
        result = [logits]
        if use_cache:
            result.append(new_caches)
        elif return_mtp:
            result.append(mtp_logits)
        if return_aux_loss:
            result.append(torch.stack(aux_losses).mean() if aux_losses
                          else x.new_zeros((), dtype=torch.float32))
        return result[0] if len(result) == 1 else tuple(result)


GPT = ModernGPT
__all__ = ['ModernGPT', 'GPT', 'TokenEmbedding', 'RMSNorm', 'RoPE',
           'CausalSelfAttention', 'SwiGLUFeedForward', 'MoEFeedForward', 'TransformerBlock']
