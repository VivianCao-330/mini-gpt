import torch
from torch import nn
import torch.nn.functional as F

# Supervised Fine-Tuning
IGNORE_LABEL = -100


def sft_example(prompt_ids, answer_ids, eos):
    if not prompt_ids:
        raise ValueError("prompt_ids must be nonempty")
    sequence = torch.tensor([*prompt_ids, *answer_ids, eos], dtype=torch.long)  # *means expanding the list sth like that
    inputs = sequence[:-1]
    targets = sequence[1:].clone()  # 因为targets要放ignore_label，所以要clone防止sequence被改
    targets[:len(prompt_ids) - 1] = IGNORE_LABEL
    return inputs, targets


def sft_loss(logits, targets):
    token_count = (targets != IGNORE_LABEL).sum().item()  # .sum() 返回的是一个装着数字的 PyTorch 张量，`.item()` 把里面的数字取成普通 Python 数字,Python 的 json.dumps() 能直接保存整数，碰到 tensor(3) 会报错
    loss_sum = F.cross_entropy(
        logits.flatten(0, 1),
        targets.flatten(),
        ignore_index=IGNORE_LABEL,
        reduction="sum",
    )
    return loss_sum, token_count  # 用 reduction="sum" 是因为不同问题/样本的回答数量不同，最后全部加起来再 average，且 token_count=0 时不会出现 NaN


# Low Rank Adaptation
class LoRALinear(torch.nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        if type(rank) is not int or rank < 1:
            raise ValueError("rank must be a positive integer")
        self.base = base  # 本身就是一个线性层，如Wq/Wk
        self.scale = alpha / rank  # 把矩阵乘法中的一个位置展开，rank 越大，相加的项越多。这说明缩小 scale 可以抵消“项数增加”带来的幅度增长，减少调超参数的需求。
        self.A = nn.Parameter(base.weight.new_empty((rank, base.in_features)))  # new empty 让数值没有初始化,两者都为零时，两者都没有更新方向。 a=1, b=0 时，b 已经可以学习
        self.B = nn.Parameter(base.weight.new_zeros((base.out_features, rank)))  # new_zeros让元素为0，both distributes space!
        nn.init.normal_(self.A, std=rank ** -0.5)  # rank 增大时，输出坐标变多，每个坐标平均变小，整体平方长度在平均意义下保留
        self.base.requires_grad_(False)

    def forward(self, inputs):
        update = F.linear(F.linear(inputs, self.A), self.B)
        return self.base(inputs) + self.scale * update


def attach_attention_lora(model, rank, alpha):
    model.requires_grad_(False)
    for block in model.blocks:
        for name in ("W_q", "W_v"):
            base = getattr(block.attention, name)  # equivalent to block.attention.name
            setattr(block.attention, name, LoRALinear(base, rank, alpha))  # projects lora


def _expected_lora_keys(model):
    keys = set()
    for prefix, module in model.named_modules():
        if isinstance(module, LoRALinear):
            head = f"{prefix}." if prefix else ""
            keys.add(f"{head}A")
            keys.add(f"{head}B")
    return keys


def lora_state_dict(model):
    state = {}
    for prefix, module in model.named_modules():
        if isinstance(module, LoRALinear):  # very necessary
            head = f"{prefix}." if prefix else ""
            state[f"{head}A"] = module.A.detach().cpu().clone()
            state[f"{head}B"] = module.B.detach().cpu().clone()
    return state


def load_lora_state(model, state=None):
    if state is None:
        return lora_state_dict(model)
    expected = _expected_lora_keys(model)
    actual = set(state)
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)
    if missing or unexpected:
        raise ValueError(
            f"LoRA state keys mismatch (missing={missing}, unexpected={unexpected})"
        )
    model.load_state_dict(state, strict=False)


