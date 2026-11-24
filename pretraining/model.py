"""Alternating dense/MoE model; existing modules and state-dict conventions."""
from functools import partial
import torch
from torch import nn
from kernels.attention import ATTENTION_BACKENDS
from models.execution import Attention, ExpertBatchedMoE, ProfiledBlock, build_compiled_swiglu
from torch.utils.checkpoint import checkpoint
from models.gpt import MoEFeedForward, TokenEmbedding, RMSNorm, build_ffn


MODEL_408M = dict(vocab_size=16384, d_model=1024, n_heads=16, n_kv_heads=4,
                 d_ff=4224, expert_d_ff=2112, n_layers=24, num_experts=4, top_k=2)


class PretrainingGPT(nn.Module):
    def __init__(self, config, *, backend='sdpa', activation_checkpointing=False,
                 moe_backend='reference', compile_ffn=False):
        super().__init__()
        self.config = dict(config)
        self.activation_checkpointing = activation_checkpointing
        if backend not in ATTENTION_BACKENDS:
            raise ValueError('Unknown attention backend')
        if moe_backend not in ('reference', 'expert_batched'):
            raise ValueError('Unknown MoE execution backend')
        attention_factory = partial(Attention, backend=backend)
        moe_factory = ExpertBatchedMoE if moe_backend == 'expert_batched' else MoEFeedForward
        ffn_factory = build_compiled_swiglu if compile_ffn else build_ffn
        c = config
        self.embedding = TokenEmbedding(c['vocab_size'], c['d_model'])
        self.blocks = nn.ModuleList()
        for layer in range(c['n_layers']):
            moe = layer % 2 == 1
            block = ProfiledBlock(c['d_model'], c['n_heads'],
                c['expert_d_ff'] if moe else c['d_ff'], n_kv_heads=c['n_kv_heads'],
                activation="swiglu", ffn_bias=False, qk_norm=True,
                use_moe=moe, num_selectable_experts=c['num_experts'],
                num_shared_experts=0, top_k=c['top_k'], attention_factory=attention_factory,
                moe_factory=moe_factory, ffn_factory=ffn_factory)
            self.blocks.append(block)
        self.final_norm = RMSNorm(c['d_model'])
        self.lm_head = nn.Linear(c['d_model'], c['vocab_size'], bias=False)

    def forward(self, tokens, return_aux_loss=False):
        x, losses = self.embedding(tokens), []
        for block in self.blocks:
            if self.activation_checkpointing and self.training and torch.is_grad_enabled():
                x, _, aux = checkpoint(block, x, use_reentrant=False)
            else:
                x, _, aux = block(x)
            if block.use_moe:
                losses.append(aux)
        logits = self.lm_head(self.final_norm(x))
        aux = torch.stack(losses).mean() if losses else logits.new_zeros(())
        return (logits, aux) if return_aux_loss else logits

    def router_stats(self):
        return [{key: value.cpu().tolist() if isinstance(value, torch.Tensor) else value
                 for key, value in block.ffn.router_stats.items()}
                for block in self.blocks if block.use_moe and block.ffn.router_stats is not None]


def archive_factory(state):
    model = PretrainingGPT(state['config']['model'], backend='sdpa',
        moe_backend=state['config'].get('moe_backend', 'reference'))
    return model, (torch.arange(8).view(1, -1) % model.config['vocab_size'],), {}
