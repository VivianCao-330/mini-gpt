"""Shared model execution variants; tensor kernels live in kernels/."""
import torch
from torch.nn import functional as F
from kernels.attention import attention as attention_core
from models.gpt import CausalSelfAttention, MoEFeedForward, SwiGLUFeedForward, TransformerBlock
from utils.profiling import region
#MoE相关的一些小优化～
class ExpertBatchedMoE(MoEFeedForward):
    def forward(self, x):
        flat = x.reshape(-1, x.shape[-1])
        logits = self.router(flat)
        indices = logits.topk(self.top_k, dim=-1).indices
        probabilities = logits.float().softmax(dim=-1)
        gates = probabilities.gather(-1, indices)
        # Each (slot, token) has exactly one expert; no capacity cap or dropping.
        slots = flat.new_zeros((self.top_k * flat.shape[0], flat.shape[1]))
        for expert_id, expert in enumerate(self.experts):
            token_indices, slot_indices = torch.where(indices == expert_id)
            if token_indices.numel() == 0:
                continue
            selected = expert(flat[token_indices])
            gate = gates[token_indices, slot_indices, None].to(selected.dtype)
            destination = slot_indices * flat.shape[0] + token_indices
            slots.index_copy_(0, destination, (selected * gate).to(flat.dtype))
        output = slots.reshape(self.top_k, *flat.shape).sum(dim=0)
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


def swiglu(x, gate_weight, up_weight, down_weight,
           gate_bias=None, up_bias=None, down_bias=None):
    return F.linear(
        F.silu(F.linear(x, gate_weight, gate_bias)) * F.linear(x, up_weight, up_bias),
        down_weight,
        down_bias,
    )


_compiled_swiglu = None


class CompiledSwiGLU(SwiGLUFeedForward):
    def forward(self, x):
        global _compiled_swiglu
        if _compiled_swiglu is None:
            # Compile the arithmetic, not data-dependent routing or logging.
            # A function wrapper preserves all state-dict/optimizer names.
            _compiled_swiglu = torch.compile(swiglu, fullgraph=True, dynamic=True)
        return _compiled_swiglu(
            x,
            self.gate_proj.weight,
            self.up_proj.weight,
            self.down_proj.weight,
            self.gate_proj.bias,
            self.up_proj.bias,
            self.down_proj.bias,
        )


def build_compiled_swiglu(d_model, d_ff, *, activation, ffn_bias):
    if activation != 'swiglu':
        raise ValueError("CompiledSwiGLU requires activation='swiglu'")
    return CompiledSwiGLU(d_model, d_ff, bias=False if ffn_bias is None else ffn_bias)


class ProfiledBlock(TransformerBlock):
    def forward(self, x, past_kv=None, use_cache=False):
        with region('attention_with_projections', x.is_cuda):
            value = self.attention(self.norm1(x), past_kv, use_cache)
        value, cache = value if use_cache else (value, None)
        x = x + value
        ffn_input = self.norm2(x) if self.use_ffn_norm else x
        with region('MoE_MLP' if self.use_moe else 'dense_MLP', x.is_cuda):
            value = self.ffn(ffn_input)
        value, aux = value if self.use_moe else (value, x.new_zeros((), dtype=torch.float32))
        return x + value, cache, aux


class Attention(CausalSelfAttention):
    def __init__(self, *args, backend, **kwargs):
        super().__init__(*args, **kwargs)
        self.backend = backend

    def forward(self, x, past_kv=None, use_cache=False):
        if past_kv is not None or use_cache or self.sliding_window is not None:
            # Generation and sliding windows keep the original attention path.
            return super().forward(x, past_kv, use_cache)
        B, T, C = x.shape
        q = self.W_q(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.W_k(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.W_v(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if self.qk_norm:
            q = self.Q_norm(q)
            k = self.K_norm(k)
        if self.use_rope:
            q = self.rope(q)
            k = self.rope(k)
        q = q.to(v.dtype)
        k = k.to(v.dtype)
        with region('attention_core', x.is_cuda):
            out = attention_core(q, k, v, backend=self.backend,
                                 is_causal=True, enable_gqa=self.n_rep != 1)
        return self.W_o(out.transpose(1, 2).reshape(B, T, C))
