"""Small deterministic fixtures for component regression tests."""
import hashlib
import torch
from models.gpt import TokenEmbedding
MODEL_KEYS = (
    "vocab_size",
    "d_model",
    "n_heads",
    "d_ff",
    "n_layers",
    "use_rope",
    "activation",
    "mtp_block_num",
    "mtp_weight",
)
BASE = dict(
    vocab_size=513,
    d_model=384,
    n_heads=6,
    d_ff=1536,
    n_layers=8,
    use_rope=True,
    activation="relu",
    batch_size=4,
    context_length=128,
    learning_rate=0.0003,
    weight_decay=0.01,
    mtp_block_num=0,
    mtp_weight=0.3,
)
VARIANTS = {
    "baseline_control": {},
    "rope_off": {"use_rope": False},
    "gelu": {"activation": "gelu"},
    "no_weight_decay": {"weight_decay": 0.0},
    "mtp_1": {"mtp_block_num": 1},
    "mtp_2": {"mtp_block_num": 2},
}
def initialize(model, seed, embedding_type=TokenEmbedding):
    """Seed each named module separately so common modules match across FFN designs."""
    for name, module in model.named_modules():
        key = int.from_bytes(hashlib.sha256(f'{seed}:{name}'.encode()).digest()[:8], 'little') % (2**63)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(key)
            if isinstance(module, torch.nn.Linear):
                module.reset_parameters()
            elif isinstance(module, embedding_type):
                with torch.no_grad():
                    module.weight.normal_(0, 0.02)

def fingerprint_parameters(model, common_only=False):
    h = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if common_only and '.ffn.' in name:
            continue
        h.update(name.encode())
        h.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
