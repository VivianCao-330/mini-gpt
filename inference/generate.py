"""Autoregressive generation with configurable sampling temperature."""
import argparse
import json
import math
from pathlib import Path
import torch
from dataset.token_cache import digest
from inference.loading import (
    ROOT, load_adapter, load_model, verify_tokenizer_hash, weight_record,
)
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


def load_text_tokenizer(tokenizer_path):
    """Load either a Hugging Face JSON tokenizer or this repo's BPE merges pickle."""
    if tokenizer_path.suffix == '.json':
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        return (
            lambda text: tokenizer.encode(text).ids,
            tokenizer.decode,
            tokenizer.token_to_id('<|endoftext|>'),
            tokenizer.get_vocab_size(),
        )
    merges = load_tokenizer(tokenizer_path)
    vocab = build_vocab(merges)
    eos = 256 + len(merges)
    vocab_size = eos + 1

    def decode(tokens):
        return b''.join(vocab[i] for i in tokens).decode('utf-8', errors='replace')

    return lambda text: encode(text, merges), decode, eos, vocab_size


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--adapter', type=Path, help='LoRA adapter archive for this checkpoint')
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
    p.add_argument('--threads', type=int, default=4, help='CPU thread count')
    a = p.parse_args()
    if not a.prompt or a.max_new_tokens < 0 or not math.isfinite(a.temperature) or a.temperature < 0:
        p.error('Require a nonempty prompt, nonnegative token count and finite nonnegative temperature')
    if a.context_window is not None and a.context_window < 1:
        p.error('context-window must be positive')
    if a.threads < 1:
        p.error('threads must be positive')
    torch.set_num_threads(a.threads)
    model, config, size, architecture = load_model(a.checkpoint, architecture=a.architecture, device=a.device,
                                                   config=json.loads(a.config.read_text()) if a.config else None)
    if a.use_cache and architecture == 'pretraining':
        p.error('PretrainingGPT exposes no model-level KV cache API; use --no-use-cache')
    recorded = weight_record(a.checkpoint).get('tokenizer')
    fallback = a.data_dir / 'bpe_merges.pkl'
    if a.data_dir.resolve() == ROOT/'data':
        fallback = a.data_dir / 'tinystories-legacy-bpe-merges.pkl'
    tokenizer_path = a.tokenizer or (ROOT / recorded if recorded else fallback)
    tokenizer_hash = digest(tokenizer_path)
    if a.adapter:
        load_adapter(model, a.adapter, a.checkpoint, tokenizer_hash)
    else:
        verify_tokenizer_hash(config['tokenizer_sha256'], tokenizer_hash)
    encode_text, decode, eos, vocab_size = load_text_tokenizer(tokenizer_path)
    ids = encode_text(a.prompt)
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
