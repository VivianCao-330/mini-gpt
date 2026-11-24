"""Load recorded model and LoRA checkpoints for inference."""

import inspect
import json
from pathlib import Path
import warnings

import torch

from dataset.token_cache import digest

ROOT = Path(__file__).resolve().parents[1]

_ARCHITECTURE_ALIASES = {
    'moderngpt': 'modern',
    'original': 'gpt',
}

_LEGACY_RESEARCH_KEYS = (
    'attention_bias',
    'head_bias',
    'learnable_rope',
    'norm_type',
    'norm_bias',
    'rope_shared_log',
)


def weight_record(path):
    directory = ROOT / 'weights'
    path = Path(path).resolve()
    if not path.is_relative_to(directory):
        return {}
    index = directory / 'index.json'
    if not index.exists():
        return {}
    registry = json.loads(index.read_text())
    record = dict(registry['local'].get(str(path.relative_to(directory)), {}))
    pinned = registry.get('tokenizer_sha256', {}).get(record.get('tokenizer'))
    if pinned:
        record.setdefault('tokenizer_sha256', pinned)
    return record


def verify_tokenizer_hash(expected, actual):
    if expected is None:
        warnings.warn(
            'Checkpoint has no recorded tokenizer SHA-256; tokenizer identity is unverified.',
            stacklevel=2,
        )
    elif actual != expected:
        raise ValueError('Tokenizer SHA-256 mismatch (missing or different tokenizer identity)')


def _normalize_architecture(name):
    key = str(name).lower()
    return _ARCHITECTURE_ALIASES.get(key, key)


def _infer_architecture(state, record, settings, model_config):
    protocol = state.get('protocol', {})
    architecture = record.get('architecture') or settings.get('architecture')
    if architecture is None:
        if 'factors' in protocol:
            architecture = 'frequency'
        elif 'expert_d_ff' in model_config:
            architecture = 'pretraining'
        else:
            raise ValueError('Pass an explicit --architecture for this checkpoint.')
    return _normalize_architecture(architecture)


def _build_model(architecture, model_config, protocol, settings):
    if architecture == 'frequency':
        from models.frequency_rope import make_study_model

        resolved = protocol['model']
        return make_study_model(resolved, protocol['seed'], **protocol['factors']), resolved
    if architecture == 'pretraining':
        from pretraining.model import PretrainingGPT

        model = PretrainingGPT(
            model_config,
            backend='sdpa',
            moe_backend=settings.get('moe_backend', 'reference'),
        )
        return model, model_config

    from models.gpt import GPT, ModernGPT
    from models.gpt_old import GPT as OldGPT

    classes = {'gpt': GPT, 'modern': ModernGPT, 'research': OldGPT}
    if architecture not in classes:
        raise ValueError(f'Unknown architecture: {architecture}')
    cls = classes[architecture]
    if 'vocab_size' not in model_config:
        raise ValueError('Pass --config with the model dimensions for these weights.')
    fields = inspect.signature(cls).parameters
    options = {key: value for key, value in model_config.items() if key in fields}
    if architecture == 'research':
        from models.frequency_rope import make_legacy_rope_model

        for name in _LEGACY_RESEARCH_KEYS:
            if name in model_config:
                options[name] = model_config[name]
        return make_legacy_rope_model(options), model_config
    return cls(**options), model_config


def load_model(path, *, architecture='auto', device='cpu', config=None):
    """Load a trusted checkpoint, or a raw state dict with recorded model settings."""
    state = torch.load(path, map_location='cpu', weights_only=True)
    record = weight_record(path)
    if record.get('role') == 'paired_initialization_part':
        raise ValueError('This file is one part of the paired initialization used before training.')
    settings = dict(state.get('config', {}))
    if config is not None:
        settings.update(config)
    tokenizer_hash = (
        state.get('identity', {}).get('tokenizer_sha256')
        or record.get('tokenizer_sha256')
        or settings.get('tokenizer_sha256')
    )
    settings['tokenizer_sha256'] = tokenizer_hash
    if record.get('context_length'):
        settings.setdefault('context_length', record['context_length'])
    protocol = state.get('protocol', {})
    model_config = settings.get('model', record.get('model_config', settings))
    if architecture == 'auto':
        architecture = _infer_architecture(state, record, settings, model_config)
    else:
        architecture = _normalize_architecture(architecture)
    if architecture == 'frequency':
        settings.setdefault('context_length', protocol['context'])
    model, resolved_config = _build_model(architecture, model_config, protocol, settings)
    model.load_state_dict(state.get('model', state), strict=True)
    return model.to(device).eval(), settings, resolved_config['vocab_size'], architecture


def load_adapter(model, adapter_path, base_path, tokenizer_sha256):
    from posttraining.algorithms import attach_attention_lora, load_lora_state
    from pretraining.model import PretrainingGPT

    state = torch.load(adapter_path, map_location="cpu", weights_only=True, mmap=True)
    settings, identity = state["config"], state["identity"]
    if not isinstance(model, PretrainingGPT) or not settings.get("lora_rank"):
        raise ValueError("Expected a PretrainingGPT LoRA adapter")
    if model.config != settings["model"] or digest(base_path) != identity["checkpoint"]:
        raise ValueError("Adapter base checkpoint mismatch")
    verify_tokenizer_hash(identity["tokenizer"], tokenizer_sha256)
    attach_attention_lora(model, settings["lora_rank"], settings["lora_alpha"])
    load_lora_state(model, state["model"])
    return model.eval()
