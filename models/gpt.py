import math

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from kernels.attention import ATTENTION_BACKENDS, attention as attention_core


class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size, d_model):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(vocab_size, d_model) * 0.02)

    def forward(self, token_ids):
        return self.weight[token_ids]


class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-8):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        mean_squared = torch.mean(x ** 2, dim=-1, keepdim=True)
        rms = torch.sqrt(mean_squared + self.eps)
        normalized = x / rms
        return self.gamma * normalized


class CausalSelfAttention(nn.Module):
    def __init__(
        self,
        d_model,
        n_heads,
        use_rope=True,
        qk_norm=False,
        sliding_window=None,
        n_kv_heads=None,
        attention_backend="manual",
    ):
        super().__init__()
        if attention_backend not in ATTENTION_BACKENDS:
            raise ValueError(f"attention_backend must be one of {ATTENTION_BACKENDS}")
        self.attention_backend = attention_backend
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        if n_kv_heads is None:
            n_kv_heads = n_heads
        if isinstance(n_kv_heads, bool) or not isinstance(n_kv_heads, int) or n_kv_heads < 1:
            raise ValueError("n_kv_heads must be a positive integer")
        if n_heads % n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_heads // n_kv_heads
        self.head_dim = d_model // n_heads
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.W_v = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)
        self.rope = RoPE(self.head_dim)
        self.qk_norm = qk_norm
        if qk_norm:
            self.Q_norm = RMSNorm(self.head_dim)
            self.K_norm = RMSNorm(self.head_dim)
        self.use_rope = use_rope
        if sliding_window is not None and (
            isinstance(sliding_window, bool) or not isinstance(sliding_window, int) or sliding_window < 1
        ):
            raise ValueError("sliding_window must be None or a positive integer")
        self.sliding_window = sliding_window

    def forward(self, x, past_kv=None, use_cache=False):
        B, T, C = x.shape
        if past_kv is not None and not use_cache:
            raise ValueError("past_kv requires use_cache=True")
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)
        Q = Q.reshape(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        K = K.reshape(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        V = V.reshape(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        # Recover absolute positions from cache metadata.
        if past_kv is None:
            past_k = None
            past_v = None
            query_start = 0
            key_start = 0
        else:
            past_k = past_kv["k"]
            past_v = past_kv["v"]
            query_start = past_kv["next_position"]
            key_start = past_kv["start_position"]
            if past_k.shape != past_v.shape:
                raise ValueError("K/V cache shapes differ")
            if past_k.shape[:2] != (B, self.n_kv_heads):
                raise ValueError("Incorrect cache batch/head shape")
            if past_k.shape[3] != self.head_dim:
                raise ValueError("Incorrect cached head dimension")
            if key_start + past_k.shape[2] != query_start:
                raise ValueError("Inconsistent cache positions")
        if self.qk_norm:
            Q = self.Q_norm(Q)
            K = self.K_norm(K)
        if self.use_rope:
            Q = self.rope(Q, position_offset=query_start)
            K = self.rope(K, position_offset=query_start)
        if past_k is not None:
            K = torch.cat([past_k, K], dim=2)
            V = torch.cat([past_v, V], dim=2)
        key_len = K.shape[2]
        new_cache = None
        if use_cache:
            next_position = query_start + T
            if self.sliding_window is None:
                cache_k = K
                cache_v = V
            else:
                # After this call, only the most recent W-1
                # positions are required for the next call.
                keep = min(self.sliding_window - 1, key_len)
                if keep == 0:
                    cache_k = K[:, :, :0, :].clone()
                    cache_v = V[:, :, :0, :].clone()
                else:
                    cache_k = K[:, :, -keep:, :].clone()
                    cache_v = V[:, :, -keep:, :].clone()
            new_cache = {
                "k": cache_k,
                "v": cache_v,
                "start_position": next_position - cache_k.shape[2],
                "next_position": next_position,
            }
        K_attn = K.repeat_interleave(self.n_rep, dim=1)
        V_attn = V.repeat_interleave(self.n_rep, dim=1)
        # Ordinary full-sequence attention can use SDPA's causal fast path.
        # Cached queries have offset positions; sliding windows add a local mask.
        is_causal = past_k is None and self.sliding_window is None
        blocked = None
        if self.attention_backend == "manual" or not is_causal:
            query_positions = torch.arange(T, device=x.device) + query_start
            key_positions = torch.arange(key_len, device=x.device) + key_start
            distance = query_positions[:, None] - key_positions[None, :]
            blocked = distance < 0
            if self.sliding_window is not None:
                blocked = blocked | (distance >= self.sliding_window)

        attention_output = attention_core(
            Q,
            K_attn,
            V_attn,
            backend=self.attention_backend,
            attn_mask=None if blocked is None else ~blocked,
            is_causal=is_causal and self.attention_backend != "manual",
        )
        attention_output = attention_output.transpose(1, 2).reshape(B, T, C)
        output = self.W_o(attention_output)

        if use_cache:
            return output, new_cache
        return output


class RoPE(nn.Module):
    def __init__(self, head_dim, base=10000):
        super().__init__()
        assert head_dim % 2 == 0
        self.head_dim = head_dim
        indices = torch.arange(0, head_dim, 2).float()
        inv_freq = 1.0 / (base ** (indices / head_dim))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, x, position_offset=0):
        B, H, T, D = x.shape
        positions = torch.arange(T, device=x.device) + position_offset
        angles = positions.reshape(T, 1) * self.inv_freq.reshape(1, D // 2)
        cos = torch.cos(angles)
        sin = torch.sin(angles)
        x_pairs = x.reshape(B, H, T, D // 2, 2)
        x1 = x_pairs[..., 0]
        x2 = x_pairs[..., 1]
        y1 = x1 * cos - x2 * sin
        y2 = x1 * sin + x2 * cos
        rotated = torch.stack([y1, y2], dim=-1)
        return rotated.reshape(B, H, T, D)


class SwiGLUFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, bias=False):
        super().__init__()
        d_hidden = (2 * d_ff) // 3
        self.gate_proj = nn.Linear(d_model, d_hidden, bias=bias)
        self.up_proj = nn.Linear(d_model, d_hidden, bias=bias)
        self.down_proj = nn.Linear(d_hidden, d_model, bias=bias)

    def forward(self, x):
        gate = nn.functional.silu(self.gate_proj(x))
        up = self.up_proj(x)
        hidden = gate * up
        return self.down_proj(hidden)


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, activation="relu", bias=True):
        super().__init__()
        if activation not in ("relu", "gelu", "silu"):
            raise ValueError("activation must be relu, gelu, or silu")
        self.activation = activation
        self.fc1 = nn.Linear(d_model, d_ff, bias=bias)
        self.fc2 = nn.Linear(d_ff, d_model, bias=bias)

    def forward(self, x):
        x = self.fc1(x)
        if self.activation == "relu":
            x = torch.relu(x)
        elif self.activation == "gelu":
            x = torch.nn.functional.gelu(x)
        else:
            x = torch.nn.functional.silu(x)
        return self.fc2(x)


def build_ffn(d_model, d_ff, activation="relu", ffn_bias=None):
    if activation == "swiglu":
        return SwiGLUFeedForward(d_model, d_ff, bias=False if ffn_bias is None else ffn_bias)
    return FeedForward(d_model, d_ff, activation=activation, bias=True if ffn_bias is None else ffn_bias)


class MoEFeedForward(nn.Module):
    def __init__(
        self,
        d_model,
        d_ff,
        num_selectable_experts=8,
        num_shared_experts=1,
        activation="relu",
        ffn_bias=None,
        top_k=2,
        *,
        ffn_factory=build_ffn,
    ):
        super().__init__()
        if type(num_selectable_experts) is not int or num_selectable_experts < 1:
            raise ValueError("num_selectable_experts must be a positive integer")
        if type(num_shared_experts) is not int or num_shared_experts < 0:
            raise ValueError("num_shared_experts must be a nonnegative integer")
        if type(top_k) is not int or not 1 <= top_k <= num_selectable_experts:
            raise ValueError("top_k must be between 1 and num_selectable_experts")
        self.num_selectable_experts = num_selectable_experts
        self.num_shared_experts = num_shared_experts
        self.experts = nn.ModuleList(
            [ffn_factory(d_model, d_ff, activation=activation, ffn_bias=ffn_bias) for _ in range(num_selectable_experts)]
        )
        self.shared_experts = nn.ModuleList(
            [ffn_factory(d_model, d_ff, activation=activation, ffn_bias=ffn_bias) for _ in range(num_shared_experts)]
        )
        self.top_k = top_k
        self.router = nn.Linear(d_model, num_selectable_experts, bias=False)
        self.router_stats = None

    def forward(self, x):
        B, T, C = x.shape
        x_flat = x.reshape(B * T, C)
        router_logits = self.router(x_flat)
        _, top_k_indices = torch.topk(router_logits, self.top_k, dim=-1)
        router_probs = torch.softmax(router_logits.float(), dim=-1)
        top_k_probs = torch.gather(router_probs, dim=-1, index=top_k_indices)
        expert_outputs = []
        for i in range(self.top_k):
            expert_index = top_k_indices[:, i]
            expert_prob = top_k_probs[:, i]
            slot_output = torch.zeros_like(x_flat)
            for j in range(self.num_selectable_experts):
                token_indices = torch.where(expert_index == j)[0]
                if token_indices.numel() == 0:
                    continue
                # 只计算实际选择了专家 j 的 token。
                selected_x = x_flat[token_indices]
                selected_output = self.experts[j](selected_x)
                selected_prob = expert_prob[token_indices].unsqueeze(-1).to(dtype=selected_output.dtype)
                weighted_output = selected_output * selected_prob
                slot_output.index_add_(0, token_indices, weighted_output.to(dtype=slot_output.dtype))
            expert_outputs.append(slot_output)
        output_flat = torch.stack(expert_outputs, dim=0).sum(dim=0)
        for expert in self.shared_experts:
            shared_output = expert(x_flat)
            output_flat = output_flat + shared_output.to(dtype=output_flat.dtype)

        # 每个专家获得的平均概率：[E]
        importance = router_probs.mean(dim=0)
        # 每个 token 的每个选择槽位，选中了哪个专家：[B*T, K, E]
        selected = nn.functional.one_hot(
            top_k_indices,
            num_classes=self.num_selectable_experts,
        ).float()
        # 在所有 token、所有选择槽位中，各专家占的比例：[E]
        load = selected.mean(dim=(0, 1))
        aux_loss = self.num_selectable_experts * (importance * load.detach()).sum()

        # Diagnostics only: do not retain the computation graph.
        with torch.no_grad():
            self.router_stats = {
                "num_tokens": B * T,
                "top_k": self.top_k,
                # Number of token assignments received by each expert: [E]
                "expert_counts": selected.sum(dim=(0, 1)).detach(),
                # Fraction of all assignments received by each expert: [E]
                "expert_load": load.detach(),
                # Average router probability for each expert: [E]
                "expert_importance": importance.detach(),
            }
        output = output_flat.reshape(B, T, C)
        return output, aux_loss


class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model,
        n_heads,
        d_ff,
        use_rope=True,
        activation="relu",
        ffn_bias=None,
        qk_norm=False,
        use_ffn_norm=True,
        sliding_window=None,
        n_kv_heads=None,
        use_moe=False,
        num_selectable_experts=8,
        num_shared_experts=1,
        top_k=2,
        attention_backend="manual",
        *,
        attention_factory=CausalSelfAttention,
        moe_factory=MoEFeedForward,
        ffn_factory=build_ffn,
    ):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attention = attention_factory(
            d_model,
            n_heads,
            use_rope,
            qk_norm=qk_norm,
            sliding_window=sliding_window,
            n_kv_heads=n_kv_heads,
            attention_backend=attention_backend,
        )
        self.use_ffn_norm = use_ffn_norm
        self.use_moe = use_moe
        if use_ffn_norm:
            self.norm2 = RMSNorm(d_model)
        if use_moe:
            self.ffn = moe_factory(
                d_model,
                d_ff,
                num_selectable_experts=num_selectable_experts,
                num_shared_experts=num_shared_experts,
                activation=activation,
                ffn_bias=ffn_bias,
                top_k=top_k,
                ffn_factory=ffn_factory,
            )
        else:
            self.ffn = ffn_factory(d_model, d_ff, activation=activation, ffn_bias=ffn_bias)

    def forward(self, x, past_kv=None, use_cache=False, return_aux_loss=False):
        if use_cache:
            attention_output, new_cache = self.attention(
                self.norm1(x), past_kv=past_kv, use_cache=True
            )
        else:
            attention_output = self.attention(self.norm1(x))
            new_cache = None
        x = x + attention_output
        ffn_input = self.norm2(x) if self.use_ffn_norm else x
        if self.use_moe:
            ffn_output, aux_loss = self.ffn(ffn_input)
        else:
            ffn_output = self.ffn(ffn_input)
            aux_loss = x.new_zeros((), dtype=torch.float32)
        x = x + ffn_output
        if use_cache:
            if return_aux_loss:
                return x, new_cache, aux_loss
            return x, new_cache
        if return_aux_loss:
            return x, aux_loss
        return x


class GPT(nn.Module):
    def __init__(
        self,
        vocab_size,
        d_model,
        n_heads,
        d_ff,
        n_layers,
        use_rope=True,
        activation="relu",
        ffn_bias=None,
        tied_embedding=False,
        qk_norm=False,
        use_ffn_norm=True,
        sliding_window=None,
        n_kv_heads=None,
        mtp_block_num=0,
        mtp_weight=0.3,
        use_checkpoint=False,
        use_moe=False,
        num_selectable_experts=8,
        num_shared_experts=1,
        top_k=2,
        moe_aux_weight=0.01,
        attention_backend="manual",
    ):
        super().__init__()
        if attention_backend not in ATTENTION_BACKENDS:
            raise ValueError(f"attention_backend must be one of {ATTENTION_BACKENDS}")
        self.attention_backend = attention_backend
        if not 0 <= moe_aux_weight < float("inf"):
            raise ValueError("moe_aux_weight must be between 0 and infinity!")
        self.use_moe = use_moe
        self.moe_aux_weight = moe_aux_weight
        moe_options = dict(
            use_moe=use_moe,
            num_selectable_experts=num_selectable_experts,
            num_shared_experts=num_shared_experts,
            top_k=top_k,
        )
        self.embedding = TokenEmbedding(vocab_size, d_model)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d_model,
                    n_heads,
                    d_ff,
                    use_rope,
                    activation,
                    ffn_bias,
                    qk_norm=qk_norm,
                    use_ffn_norm=use_ffn_norm,
                    sliding_window=sliding_window,
                    n_kv_heads=n_kv_heads,
                    attention_backend=attention_backend,
                    **moe_options,
                )
                for _ in range(n_layers)
            ]
        )
        self.final_norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        if tied_embedding:
            self.lm_head.weight = self.embedding.weight
        self.mtp_block_num = mtp_block_num
        self.mtp_weight = mtp_weight
        self.use_checkpoint = use_checkpoint
        if type(mtp_block_num) is not int or mtp_block_num < 0:
            raise ValueError("mtp_block_num must be a nonnegative integer!")
        if mtp_weight < 0:
            raise ValueError("mtp_weight must be nonnegative")

        # Each MTP depth has its own trainable parameters.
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
            self.mtp_blocks.append(
                TransformerBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    use_rope=use_rope,
                    activation=activation,
                    ffn_bias=ffn_bias,
                    qk_norm=qk_norm,
                    use_ffn_norm=use_ffn_norm,
                    sliding_window=sliding_window,
                    n_kv_heads=n_kv_heads,
                    attention_backend=attention_backend,
                    **moe_options,
                )
            )
            self.mtp_output_norms.append(RMSNorm(d_model))

    def forward(
        self,
        token_ids,
        past_key_values=None,
        use_cache=False,
        return_mtp=False,
        full_tokens=None,
        return_aux_loss=False,
    ):
        x = self.embedding(token_ids)
        if use_cache and return_mtp:
            raise NotImplementedError("Chunked cached MTP forward is not implemented.")
        if past_key_values is not None and not use_cache:
            raise ValueError("past_key_values requires use_cache=True")
        if past_key_values is None:
            past_key_values = [None] * len(self.blocks)
        if len(past_key_values) != len(self.blocks):
            raise ValueError("Incorrect number of layer caches")
        new_key_values = []
        aux_losses = []

        def mean_aux_loss():
            if aux_losses:
                return torch.stack(aux_losses).mean()
            return x.new_zeros((), dtype=torch.float32)

        for block, layer_cache in zip(self.blocks, past_key_values):
            if use_cache:
                result = block(x, past_kv=layer_cache, use_cache=True, return_aux_loss=return_aux_loss)
                if return_aux_loss:
                    x, new_cache, aux = result
                    if block.use_moe:
                        aux_losses.append(aux)
                else:
                    x, new_cache = result
                new_key_values.append(new_cache)
            else:
                if self.use_checkpoint and self.training and torch.is_grad_enabled():
                    result = checkpoint(block, x, return_aux_loss=return_aux_loss, use_reentrant=False)
                else:
                    result = block(x, return_aux_loss=return_aux_loss)
                if return_aux_loss:
                    x, aux = result
                    if block.use_moe:
                        aux_losses.append(aux)
                else:
                    x = result
        x = self.final_norm(x)
        main_logits = self.lm_head(x)
        if not return_mtp:
            if use_cache:
                if return_aux_loss:
                    return main_logits, new_key_values, mean_aux_loss()
                return main_logits, new_key_values
            if return_aux_loss:
                return main_logits, mean_aux_loss()
            return main_logits
        if self.mtp_block_num == 0:
            if return_aux_loss:
                return main_logits, [], mean_aux_loss()
            return main_logits, []
        if full_tokens is None:
            raise ValueError("full_tokens must contain the input sequence and its next-token target")
        B, T = token_ids.shape
        if full_tokens.shape != (B, T + 1):
            raise ValueError("full_tokens must have shape (B, T+1)")
        if not torch.equal(full_tokens[:, :-1], token_ids):
            raise ValueError("full_tokens[:,:-1] must match token_ids")
        if T <= self.mtp_block_num:
            raise ValueError("Not enough positions for MTP depth")

        mtp_logits = []
        h = x
        for i in range(self.mtp_block_num):
            depth = i + 1
            h = h[:, :-1, :]
            next_ids = full_tokens[:, depth:-1]
            token_embedding = self.embedding(next_ids)
            assert h.shape == token_embedding.shape
            fused = (
                self.mtp_hidden_proj[i](self.mtp_hidden_norms[i](h))
                + self.mtp_token_proj[i](self.mtp_token_norms[i](token_embedding))
            )
            block = self.mtp_blocks[i]
            if self.use_checkpoint and self.training and torch.is_grad_enabled():
                result = checkpoint(block, fused, return_aux_loss=return_aux_loss, use_reentrant=False)
            else:
                result = block(fused, return_aux_loss=return_aux_loss)
            if return_aux_loss:
                h, aux = result
                if block.use_moe:
                    aux_losses.append(aux)
            else:
                h = result
            depth_logits = self.lm_head(self.mtp_output_norms[i](h))
            mtp_logits.append(depth_logits)
        if return_aux_loss:
            return main_logits, mtp_logits, mean_aux_loss()
        return main_logits, mtp_logits

    @classmethod
    def from_config(cls, config):
        from models.config import GPTConfig

        resolved = config if isinstance(config, GPTConfig) else GPTConfig.from_dict(config)
        return cls(**resolved.to_dict())


MOE_DEFAULTS = dict(
    use_moe=False,
    num_selectable_experts=8,
    num_shared_experts=1,
    top_k=2,
    moe_aux_weight=0.01,
)


def moe_model_kwargs(config):
    """Old dense checkpoints need no additional model arguments."""
    if not config.get("use_moe", False):
        return {}
    return {k: config.get(k, default) for k, default in MOE_DEFAULTS.items()}


def _integer(name, value, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')


class ModernGPT(GPT):
    """Historical fixed SwiGLU/QK-normalized recipe, using the shared GPT."""

    def __init__(
        self,
        vocab_size,
        d_model,
        n_heads,
        d_ff,
        n_layers,
        *,
        n_kv_heads=None,
        tied_embedding=False,
        use_moe=False,
        num_selectable_experts=8,
        num_shared_experts=1,
        top_k=2,
        moe_aux_weight=0.01,
        mtp_block_num=0,
        mtp_weight=0.3,
        use_checkpoint=False,
    ):
        for name, value in dict(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            n_layers=n_layers,
        ).items():
            _integer(name, value)
        _integer('mtp_block_num', mtp_block_num, 0)
        for name, value in dict(moe_aux_weight=moe_aux_weight, mtp_weight=mtp_weight).items():
            if not math.isfinite(value) or value < 0:
                raise ValueError(f'{name} must be finite and nonnegative')
        super().__init__(
            vocab_size,
            d_model,
            n_heads,
            d_ff,
            n_layers,
            activation='swiglu',
            ffn_bias=False,
            qk_norm=True,
            n_kv_heads=n_kv_heads,
            tied_embedding=tied_embedding,
            use_moe=use_moe,
            num_selectable_experts=num_selectable_experts,
            num_shared_experts=num_shared_experts,
            top_k=top_k,
            moe_aux_weight=moe_aux_weight,
            mtp_block_num=mtp_block_num,
            mtp_weight=mtp_weight,
            use_checkpoint=use_checkpoint,
        )
