"""Document-masked GPT and shared or layer-specific RoPE frequencies."""
import hashlib

import torch
from torch import nn

from .gpt_old import CausalSelfAttention, GPT, RMSNorm, RoPE, TokenEmbedding


class SharedLogRoPE(RoPE):
    """Keep the historical inv_freq buffer and log_scale parameter names."""

    def __init__(self, rope, log_scale):
        super().__init__(rope.head_dim)
        self.inv_freq = rope.inv_freq
        self.log_scale = log_scale

    def frequency(self):
        return self.inv_freq * self.log_scale.exp()


def make_legacy_rope_model(config, *, model_class=GPT):
    """Build the parameter layout expected by earlier research checkpoints."""
    options = dict(config)
    learn_direct = options.pop('learnable_rope', False)
    share_log = options.pop('rope_shared_log', False)
    layer_norm = {'rms': False, 'layer': True}[options.pop('norm_type', 'rms')]
    norm_bias = options.pop('norm_bias', False)
    attention_bias = options.pop('attention_bias', False)
    head_bias = options.pop('head_bias', False)
    if learn_direct and share_log:
        raise ValueError('shared log RoPE and direct frequency learning are mutually exclusive')

    model = model_class(**options)
    if layer_norm or attention_bias:
        for parent in list(model.modules()):
            if layer_norm:
                for name, child in list(parent.named_children()):
                    if isinstance(child, RMSNorm):
                        setattr(parent, name, nn.LayerNorm(child.gamma.numel(), eps=child.eps, bias=norm_bias))
            if attention_bias and isinstance(parent, CausalSelfAttention):
                for name in ('W_q', 'W_k', 'W_v', 'W_o'):
                    linear = getattr(parent, name)
                    linear.bias = nn.Parameter(torch.zeros_like(linear.weight[:, 0]))
    if head_bias:
        model.lm_head.bias = nn.Parameter(torch.zeros_like(model.lm_head.weight[:, 0]))
    if not (learn_direct or share_log):
        return model

    shared = None
    for attention in model.modules():
        if not isinstance(attention, CausalSelfAttention):
            continue
        rope = attention.rope
        if learn_direct:
            frequency = nn.Parameter(rope.inv_freq.clone())
            del rope.inv_freq
            rope.register_parameter('inv_freq', frequency)
        else:
            if shared is None:
                shared = nn.Parameter(torch.zeros_like(rope.inv_freq))
            attention.rope = SharedLogRoPE(rope, shared)
    return model


def initialize(model, seed):
    for name, module in model.named_modules():
        key = int.from_bytes(hashlib.sha256(f'{seed}:{name}'.encode()).digest()[:8], 'little') % (2 ** 63)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(key)
            if isinstance(module, nn.Linear):
                module.reset_parameters()
            elif isinstance(module, TokenEmbedding):
                with torch.no_grad():
                    module.weight.normal_(0, 0.02)


class StudyRoPE(nn.Module):
    def __init__(self, base, parameter, parameterization):
        super().__init__()
        self.register_buffer('base_frequency', base.clone())
        self.frequency_parameter = parameter
        self.parameterization = parameterization

    def frequency(self):
        if self.parameterization == 'log':
            return self.base_frequency * self.frequency_parameter.exp()
        return self.frequency_parameter

    def forward(self, x, position_offset=0):
        B, H, T, D = x.shape
        angles = (torch.arange(T, device=x.device) + position_offset)[:, None] * self.frequency()[None, :]
        pairs = x.reshape(B, H, T, D // 2, 2)
        a, b = pairs[..., 0], pairs[..., 1]
        return torch.stack(
            (a * angles.cos() - b * angles.sin(), a * angles.sin() + b * angles.cos()),
            dim=-1,
        ).reshape(B, H, T, D)


class DocumentGPT(GPT):
    def forward(self, token_ids, *args, document_ids=None, **kwargs):
        attentions = [b.attention for b in self.blocks]
        if document_ids is not None:
            if document_ids.shape != token_ids.shape:
                raise ValueError("document_ids must match token_ids")
            if self.use_checkpoint:
                raise ValueError("Packed masking checkpoint recomputation is not supported")
        for attention in attentions:
            attention._study_document_ids = document_ids
        try:
            return super().forward(token_ids, *args, **kwargs)
        finally:
            for attention in attentions:
                attention._study_document_ids = None


def make_study_model(
    config,
    seed,
    initialization='standard',
    sharing='global',
    parameterization='log',
    train_frequency=True,
    independent_layer_initialization=False,
):
    if (
        initialization not in ('standard', 'random')
        or sharing not in ('global', 'layer')
        or parameterization not in ('direct', 'log')
    ):
        raise ValueError('Invalid study factor')
    if independent_layer_initialization and (initialization != 'random' or sharing != 'layer'):
        raise ValueError('Independent layer initialization requires random, layer-specific frequencies')
    model = make_legacy_rope_model(config, model_class=DocumentGPT)
    initialize(model, seed)
    modules = [m for m in model.modules() if hasattr(m, 'rope') and isinstance(m.rope, RoPE)]
    standard = modules[0].rope.inv_freq.detach().clone()
    g = torch.Generator().manual_seed(seed + 100000)
    if initialization == 'standard':
        initial = standard
    else:
        log_min, log_max = standard.min().log(), standard.max().log()
        initial = (log_min + (log_max - log_min) * torch.rand(standard.shape, generator=g)).exp()
    # Identical initial frequency vector in every layer even for untied variants.
    # Thus global-vs-layer comparisons change parameter tying, not initial values.
    encoded = (initial / standard).log() if parameterization == 'log' else initial
    shared = nn.Parameter(encoded.clone(), requires_grad=train_frequency)
    for index, m in enumerate(modules):
        layer_encoded = encoded
        if independent_layer_initialization and index > 0:
            log_min, log_max = standard.min().log(), standard.max().log()
            layer_initial = (log_min + (log_max - log_min) * torch.rand(standard.shape, generator=g)).exp()
            layer_encoded = (layer_initial / standard).log() if parameterization == 'log' else layer_initial
        p = shared if sharing == 'global' else nn.Parameter(layer_encoded.clone(), requires_grad=train_frequency)
        m.rope = StudyRoPE(standard, p, parameterization)
    return model
