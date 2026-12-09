"""Optional execution paths for MoE and SwiGLU."""
import torch
from torch.nn import functional as F
from models.gpt import MoEFeedForward, SwiGLUFeedForward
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
