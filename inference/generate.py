"""Autoregressive generation with configurable sampling temperature."""
import argparse
import inspect
import json
import math
import warnings
from pathlib import Path
import torch
from dataset.token_cache import digest
from tokenization.tokenizer import load_tokenizer, encode, build_vocab


def _validate_temperature(temperature):
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and nonnegative")


def _select_token(logits, temperature):
    if temperature == 0:
        return torch.argmax(logits, dim=-1, keepdim=True)
    return torch.multinomial(
        torch.softmax(logits / temperature, dim=-1), num_samples=1,
    )


def generate(
    model,
    prompt_ids,
    max_new_tokens,
    context_window=None,
    eos_id=None,
    temperature=1.0,
    use_cache=False,
):
    """Generate with optional KV caching and a shared sampling policy.

    context_window crops inputs only in uncached mode (None uses full history).
    Cached mode prefills the full prompt once, then processes one new token per
    step; the model's sliding_window controls KV eviction. No cache rebuilds.
    Temperature zero selects greedy decoding.
    """
    _validate_temperature(temperature)
    if use_cache:
        return _generate_cached(model, prompt_ids, max_new_tokens, eos_id, temperature)

    model.eval()
    if prompt_ids.shape[0] != 1:
        raise ValueError(
            "This EOS-aware generator currently supports batch size 1."
        )

    with torch.no_grad():
        return _decode_tokens(
            prompt_ids, max_new_tokens, eos_id,
            next_logits=lambda tokens, step: model(
                tokens if context_window is None else tokens[:, -context_window:]
            ),
            select_token=lambda logits: _select_token(logits, temperature),
        )


def _decode_tokens(prompt_ids, max_new_tokens, eos_id, next_logits, select_token):
    """Shared token loop; callers retain their context and sampling policies."""
    tokens = prompt_ids.clone()
    for step in range(max_new_tokens):
        logits = next_logits(tokens, step)
        next_token = select_token(logits[:, -1, :])
        tokens = torch.cat([tokens, next_token], dim=1)
        if eos_id is not None and next_token.item() == eos_id:
            break
    return tokens


def generate_cached(
        model,
        prompt_ids,
        max_new_tokens,
        eos_id=None,
        temperature=1.0,
):
    """Compatibility wrapper for generate(..., use_cache=True)."""
    return generate(
        model, prompt_ids, max_new_tokens,
        eos_id=eos_id, temperature=temperature, use_cache=True,
    )


@torch.inference_mode()
def _generate_cached(model, prompt_ids, max_new_tokens, eos_id, temperature):
    if prompt_ids.ndim != 2 or prompt_ids.shape[0]!=1:
        raise ValueError("Expected prompt_ids shape(1,T)")
    if prompt_ids.shape[1] == 0:
        raise ValueError("Prompt must contain at least one token")
    if max_new_tokens<0:
        raise ValueError("max_new_tokens must be nonnegative")
    model.eval()
    if max_new_tokens == 0:
        return prompt_ids.clone()
    cache = None

    def next_logits(tokens, step):
        nonlocal cache
        if step == 0:
            # Prefill once, then decode only the newest token.
            logits, cache = model(prompt_ids, use_cache=True)
        else:
            logits, cache = model(
                tokens[:, -1:], past_key_values=cache, use_cache=True,
            )
        return logits

    return _decode_tokens(
        prompt_ids, max_new_tokens, eos_id, next_logits,
        select_token=lambda logits: _select_token(logits, temperature),
    )


def evict_kv(cache, window_size):
    """
    Keep the most recent W-1 K/V positions.
    Intended for one-token-at-a-time decoding.
    """
    if window_size<1:
        raise ValueError("window_size must be positive")
    keep=window_size-1
    if keep==0:
        k=cache["k"][:,:,:0,:]
        v=cache["v"][:,:,:0,:]
    else:
        k=cache["k"][:,:,-keep:,:]
        v=cache["v"][:,:,-keep:,:]
    next_position=cache["next_position"]
    return{
        "k":k,
        "v":v,
        "start_position":next_position - k.shape[2],
        "next_position":next_position
    }


ROOT = Path(__file__).resolve().parents[1]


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
        warnings.warn('Checkpoint has no recorded tokenizer SHA-256; tokenizer identity is unverified.',
                      stacklevel=2)
    elif actual != expected:
        raise ValueError('Tokenizer SHA-256 mismatch (missing or different tokenizer identity)')


def load_model(path, *, architecture='auto', device='cpu', config=None):
    """Load a trusted checkpoint, or a raw state dict with recorded model settings."""
    state = torch.load(path, map_location='cpu', weights_only=True)
    record = weight_record(path)
    if record.get('role') == 'paired_initialization_part':
        raise ValueError('This file is one part of the paired initialization used before training.')
    settings = dict(state.get('config', {}))
    if config is not None:
        settings.update(config)
    tokenizer_hash = (state.get('identity', {}).get('tokenizer_sha256')
                      or record.get('tokenizer_sha256') or settings.get('tokenizer_sha256'))
    settings['tokenizer_sha256'] = tokenizer_hash
    if record.get('context_length'):
        settings.setdefault('context_length', record['context_length'])
    protocol = state.get('protocol', {})
    model_config = settings.get('model', record.get('model_config', settings))
    if architecture == 'auto':
        architecture = record.get('architecture') or settings.get('architecture')
        if architecture is None:
            if 'factors' in protocol:
                architecture = 'frequency'
            elif 'expert_d_ff' in model_config:
                architecture = 'pretraining'
            else:
                raise ValueError('Pass an explicit --architecture for this checkpoint.')
        architecture = {'moderngpt': 'modern', 'original': 'gpt'}.get(architecture.lower(), architecture.lower())
    if architecture == 'frequency':
        from models.frequency_rope import make_study_model
        model_config = protocol['model']
        model = make_study_model(model_config, protocol['seed'], **protocol['factors'])
        settings.setdefault('context_length', protocol['context'])
    elif architecture == 'pretraining':
        from pretraining.model import PretrainingGPT
        model = PretrainingGPT(model_config, backend='sdpa',
                              moe_backend=settings.get('moe_backend', 'reference'))
    else:
        from models.gpt import GPT, ModernGPT
        from models.gpt_old import GPT as OldGPT
        classes = {'gpt': GPT, 'modern': ModernGPT, 'research': OldGPT}
        if architecture not in classes:
            raise ValueError(f'Unknown architecture: {architecture}')
        cls = classes[architecture]
        if 'vocab_size' not in model_config:
            raise ValueError('Pass --config with the model dimensions for these weights.')
        fields = inspect.signature(cls).parameters
        options = {k: v for k, v in model_config.items() if k in fields}
        if architecture == 'research':
            from models.frequency_rope import make_legacy_rope_model
            for name in ('learnable_rope', 'rope_shared_log'):
                if name in model_config:
                    options[name] = model_config[name]
            model = make_legacy_rope_model(options)
        else:
            model = cls(**options)
    model.load_state_dict(state.get('model', state), strict=True)
    return model.to(device).eval(), settings, model_config['vocab_size'], architecture


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--config', type=Path, help='Model configuration for external raw weights')
    p.add_argument('--architecture', choices=['auto', 'gpt', 'modern', 'research', 'frequency', 'pretraining'], default='auto')
    p.add_argument('--tokenizer', type=Path, help='Matching BPE merges (.pkl) or historical ByteLevel tokenizer (.json)')
    p.add_argument('--data-dir', type=Path, default=ROOT/'data', help='Fallback tokenizer directory')
    p.add_argument('--prompt', default='Once upon a time')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--max-new-tokens', type=int, default=100)
    p.add_argument('--context-window', type=int, help='Uncached context crop; defaults to checkpoint context_length')
    p.add_argument('--temperature', type=float, default=1.)
    p.add_argument('--use-cache', action=argparse.BooleanOptionalAction, default=False)
    p.add_argument('--device', choices=['cpu', 'mps', 'cuda'], default='cpu')
    a = p.parse_args()
    if not a.prompt or a.max_new_tokens < 0 or not math.isfinite(a.temperature) or a.temperature < 0:
        p.error('Require a nonempty prompt, nonnegative token count and finite nonnegative temperature')
    if a.context_window is not None and a.context_window < 1:
        p.error('context-window must be positive')
    torch.set_num_threads(4)
    model, config, size, architecture = load_model(a.checkpoint, architecture=a.architecture, device=a.device,
                                                   config=json.loads(a.config.read_text()) if a.config else None)
    if a.use_cache and architecture == 'pretraining':
        p.error('PretrainingGPT exposes no model-level KV cache API; use --no-use-cache')
    recorded = weight_record(a.checkpoint).get('tokenizer')
    fallback = a.data_dir / 'bpe_merges.pkl'
    if a.data_dir.resolve() == ROOT/'data':
        fallback = a.data_dir / 'tinystories-legacy-bpe-merges.pkl'
    tokenizer_path = a.tokenizer or (ROOT / recorded if recorded else fallback)
    verify_tokenizer_hash(config['tokenizer_sha256'], digest(tokenizer_path))
    if tokenizer_path.suffix == '.json':
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        ids = tokenizer.encode(a.prompt).ids
        eos = tokenizer.token_to_id('<|endoftext|>')
        vocab_size = tokenizer.get_vocab_size()
        decode = tokenizer.decode
    else:
        merges = load_tokenizer(tokenizer_path)
        vocab = build_vocab(merges)
        eos = 256 + len(merges)
        vocab_size = eos + 1
        ids = encode(a.prompt, merges)
        def decode(tokens):
            return b''.join(vocab[i] for i in tokens).decode('utf-8', errors='replace')
    if size != vocab_size:
        raise ValueError('Tokenizer/checkpoint vocabulary mismatch')
    prompt = torch.tensor([ids], dtype=torch.long, device=a.device)
    torch.manual_seed(a.seed)
    ids = generate(model, prompt, a.max_new_tokens,
                   a.context_window or config.get('context_length'), eos,
                   temperature=a.temperature, use_cache=a.use_cache)[0].tolist()
    if ids[-1] == eos:
        ids.pop()
    print(decode(ids))


if __name__ == '__main__':
    main()
