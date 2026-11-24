"""Structured configuration dataclasses for GPT models."""
from dataclasses import asdict, dataclass, fields
import math

from kernels.attention import ATTENTION_BACKENDS

VALID_ACTIVATIONS = ('relu', 'gelu', 'silu', 'swiglu')


def _require_int(name, value, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')


@dataclass(frozen=True)
class GPTConfig:
    vocab_size: int
    d_model: int
    n_heads: int
    d_ff: int
    n_layers: int
    use_rope: bool = True
    activation: str = 'relu'
    ffn_bias: object = None
    tied_embedding: bool = False
    qk_norm: bool = False
    use_ffn_norm: bool = True
    sliding_window: object = None
    n_kv_heads: object = None
    mtp_block_num: int = 0
    mtp_weight: float = 0.3
    use_checkpoint: bool = False
    use_moe: bool = False
    num_selectable_experts: int = 8
    num_shared_experts: int = 1
    top_k: int = 2
    moe_aux_weight: float = 0.01
    attention_backend: str = 'manual'

    def __post_init__(self):
        for name in ('vocab_size', 'd_model', 'n_heads', 'd_ff', 'n_layers'):
            _require_int(name, getattr(self, name), 1)
        if self.d_model % self.n_heads != 0:
            raise ValueError('d_model must be divisible by n_heads')
        if self.n_kv_heads is not None:
            _require_int('n_kv_heads', self.n_kv_heads, 1)
            if self.n_heads % self.n_kv_heads != 0:
                raise ValueError('n_heads must be divisible by n_kv_heads')
        if self.sliding_window is not None:
            _require_int('sliding_window', self.sliding_window, 1)
        if self.activation not in VALID_ACTIVATIONS:
            raise ValueError(f'activation must be one of {VALID_ACTIVATIONS}')
        if self.attention_backend not in ATTENTION_BACKENDS:
            raise ValueError(f'attention_backend must be one of {ATTENTION_BACKENDS}')
        _require_int('mtp_block_num', self.mtp_block_num, 0)
        if not math.isfinite(self.mtp_weight) or self.mtp_weight < 0:
            raise ValueError('mtp_weight must be finite and nonnegative')
        if not math.isfinite(self.moe_aux_weight) or self.moe_aux_weight < 0:
            raise ValueError('moe_aux_weight must be finite and nonnegative')
        _require_int('num_selectable_experts', self.num_selectable_experts, 1)
        _require_int('num_shared_experts', self.num_shared_experts, 0)
        _require_int('top_k', self.top_k, 1)
        if self.top_k > self.num_selectable_experts:
            raise ValueError('top_k must be between 1 and num_selectable_experts')

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data, *, strict=False):
        known = {field.name for field in fields(cls)}
        if strict:
            unknown = sorted(set(data) - known)
            if unknown:
                raise ValueError(f'Unknown GPTConfig fields: {unknown}')
        return cls(**{key: value for key, value in data.items() if key in known})
