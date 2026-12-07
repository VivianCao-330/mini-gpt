import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
import engines.losses

IGNORE_LABEL = -100


def collate_next_token(batch,*,eos):
    inputs, targets=zip(*batch)#把每条样本的输入和目标分开。假设 batch = [(x0, y0), (x1, y1)]，`*batch` 把两个样本展开给 zip，`zip` 再把第一项归成 (x0, x1)，第二项归成 (y0, y1)。
    return(
        pad_sequence(inputs, batch_first=True, padding_value=eos),
        pad_sequence(targets, batch_first=True, padding_value=IGNORE_LABEL),
    )

# Supervised Fine-Tuning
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

# Direct Preference Optimization
def completion_example(prompt_ids, completion_ids, eos, *, append_eos=True):
    if len(prompt_ids)==0:
        raise ValueError("prompt_ids must be nonempty")
    completion=list(completion_ids)#会复制一份,这样函数可以给训练用的序列加 EOS，调用者手里的原始回答remains the same
    if append_eos and completion[-1:] != [eos]:#[-1] 取最后一个元素，`[-1:]` 取从最后一个位置到结尾的一段列表。空列表的时候，前者报错，后者为空～
    # equivalent to: if append_eos and (not completion or completion[-1]!=eos): , where completion is needed cuz 当 completion = [] 时，它会让 Python 跳过 completion[-1]，避免 IndexError
        completion.append(eos)
    tokens=torch.tensor([*prompt_ids,*completion], dtype=torch.long)#long = int64
    inputs=tokens[:-1]
    targets=tokens[1:].clone()
    targets[:len(prompt_ids)-1]=IGNORE_LABEL
    completion_mask= targets != IGNORE_LABEL
    return inputs, targets, completion_mask

def token_logprobs(logits, targets, completion_mask):
    targets=targets.masked_fill(~completion_mask, IGNORE_LABEL)#masked_fill(...)` 会返回一个新张量。写 targets = ... 只是让函数里的 targets 这个名字指向新张量，调用者手里的原张量保持原值。
    token_losses=engines.losses.main_loss_from_logits(logits, targets, reduction="none")
    return -token_losses.reshape_as(targets)

def dpo_loss(chosen_logp, rejected_logp, ref_chosen_logp, ref_rejected_logp, *, beta=0.1):
    delta=beta*((chosen_logp-ref_chosen_logp)-(rejected_logp-ref_rejected_logp))
    return -F.logsigmoid(delta).mean()

#Group Relative Preference Optimization
def group_advantages(rewards, *, eps=1e-8):# rewards: [题目数, 每题回答数]
    rewards=rewards.detach().float() #detach makes it lose capabilities of being updatable, float() may enhance its precision
    mean=rewards.mean(dim=-1,keepdim=True)
    std=rewards.std(dim=-1,correction=0,keepdim=True)
    return (rewards-mean)/(std+eps)
def kl_k3(z):
    # z = log p_ref - log p_current，计算 e^z - 1 - z >= 0；近零用泰勒多项式保住相减精度
    small = z.abs() < 1e-2
    z_small = torch.where(small, z, torch.zeros_like(z))
    z_large = torch.where(small, torch.zeros_like(z), z)
    poly = z_small * z_small * (0.5 + z_small * (1.0 / 6.0 + z_small * (1.0 / 24.0 + z_small / 120.0)))
    exact = torch.expm1(z_large) - z_large
    return torch.where(small, poly, exact)


def grpo_policy_loss(logp, old_logp, advantages, completion_mask, *, clip_eps=0.2, ref_logp=None, kl_coef=0.0):
    #logp和old_logp:[回答总数，token数]
    if kl_coef < 0:
        raise ValueError("kl_coef must be nonnegative")
    if kl_coef > 0 and ref_logp is None:
        raise ValueError("ref_logp is required when kl_coef > 0")
    advantage = advantages.detach().reshape(-1, 1)
    log_ratio = logp - old_logp.detach()
    ratio = log_ratio.masked_fill(~completion_mask, 0.0).exp()
    clipped_ratio = ratio.clamp(1 - clip_eps, 1 + clip_eps)
    per_token_loss = -torch.minimum(ratio * advantage, clipped_ratio * advantage)
    if kl_coef > 0:
        z = (ref_logp.detach() - logp).masked_fill(~completion_mask, 0.0)
        per_token_loss = per_token_loss + kl_coef * kl_k3(z)
    per_token_loss = per_token_loss.masked_fill(~completion_mask, 0.0)
    lengths = completion_mask.sum(dim=-1).clamp(1)#in case denominator becomes zero
    return (per_token_loss.sum(dim=-1) / lengths).mean()

# Dr. GRPO
def dr_grpo_advantages(rewards):
    rewards = rewards.detach().float()
    return rewards - rewards.mean(dim=-1, keepdim=True)

def dr_grpo_policy_loss(logp, old_logp, advantages, completion_mask, *, max_completion_tokens, clip_eps=0.2, ref_logp=None, kl_coef=0.0):
    if max_completion_tokens < 1:
        raise ValueError("max_completion_tokens must be at least 1")
    if kl_coef < 0:
        raise ValueError("kl_coef must be nonnegative")
    if kl_coef > 0 and ref_logp is None:
        raise ValueError("ref_logp is required when kl_coef > 0")
    advantage = advantages.detach().reshape(-1, 1)
    log_ratio = logp - old_logp.detach()
    ratio = log_ratio.masked_fill(~completion_mask, 0.0).exp()
    clipped_ratio = ratio.clamp(1 - clip_eps, 1 + clip_eps)
    per_token_loss = -torch.minimum(ratio * advantage, clipped_ratio * advantage)
    if kl_coef > 0:
        z = (ref_logp.detach() - logp).masked_fill(~completion_mask, 0.0)
        per_token_loss = per_token_loss + kl_coef * kl_k3(z)
    per_token_loss = per_token_loss.masked_fill(~completion_mask, 0.0)
    return (per_token_loss.sum(dim=-1) / max_completion_tokens).mean()

# Soft Adaptive Policy Optimization (SAPO)
def sapo_policy_loss(logp, old_logp, advantages, completion_mask, *, tau_pos=1.0, tau_neg=1.05, ref_logp=None, kl_coef=0.0):
    if tau_pos <= 0 or tau_neg <= 0:
        raise ValueError("tau_pos and tau_neg must be positive")
    if kl_coef < 0:
        raise ValueError("kl_coef must be nonnegative")
    if kl_coef > 0 and ref_logp is None:
        raise ValueError("ref_logp is required when kl_coef > 0")
    advantage = advantages.detach().reshape(-1, 1)
    log_ratio = logp - old_logp.detach()
    ratio = log_ratio.masked_fill(~completion_mask, 0.0).exp()
    tau = torch.full_like(ratio, tau_neg).masked_fill(advantage > 0, tau_pos)
    gate = (4.0 / tau) * torch.sigmoid(tau * (ratio - 1.0))
    per_token_loss = -(gate * advantage)
    if kl_coef > 0:
        z = (ref_logp.detach() - logp).masked_fill(~completion_mask, 0.0)
        per_token_loss = per_token_loss + kl_coef * kl_k3(z)
    per_token_loss = per_token_loss.masked_fill(~completion_mask, 0.0)
    lengths = completion_mask.sum(dim=-1).clamp(1)
    return (per_token_loss.sum(dim=-1) / lengths).mean()

# REINFORCE Leave-One-Out (RLOO)
def rloo_advantages(rewards):
    if rewards.size(-1) < 2:
        raise ValueError("RLOO requires group_size >= 2")
    rewards = rewards.detach().float()
    group_size = rewards.size(-1)
    baseline = (rewards.sum(dim=-1, keepdim=True) - rewards) / (group_size - 1)
    return rewards - baseline

def rloo_policy_loss(logp, advantages, completion_mask):
    seq_logp = logp.masked_fill(~completion_mask, 0.0).sum(dim=-1)
    return -(advantages.detach().reshape(-1) * seq_logp).mean()

# On-Policy Distillation (OPD): full-vocab exact reverse KL on valid completion tokens
def opd_loss(student_logits, teacher_logits, completion_mask):
    if student_logits.shape != teacher_logits.shape:
        raise ValueError("student_logits and teacher_logits must have the same shape")
    student_logp = F.log_softmax(student_logits, dim=-1)
    teacher_logp = F.log_softmax(teacher_logits.detach(), dim=-1)
    per_token_kl = (student_logp.exp() * (student_logp - teacher_logp)).sum(dim=-1)
    per_token_kl = per_token_kl.masked_fill(~completion_mask, 0.0)
    lengths = completion_mask.sum(dim=-1).clamp(1)
    return (per_token_kl.sum(dim=-1) / lengths).mean()

# Proximal Policy Optimization (PPO)
class PolicyWithValueHead(nn.Module):
    def __init__(self, policy, *, detach_value_backbone=False):
        super().__init__()
        self.policy = policy
        self.value_head = nn.Linear(
            policy.lm_head.in_features,
            1,
            device=policy.lm_head.weight.device,
            dtype=policy.lm_head.weight.dtype,
        )
        self.detach_value_backbone = detach_value_backbone

    def forward(self, token_ids):
        captured = []
        handle = self.policy.final_norm.register_forward_hook(lambda _module, _inputs, output: captured.append(output))
        try:
            logits = self.policy(token_ids)
        finally:
            handle.remove()
        hidden = captured[0].detach() if self.detach_value_backbone else captured[0]
        values = self.value_head(hidden).squeeze(-1)
        return logits, values

def compute_gae(rewards, values, completion_mask, bootstrap_values, *, gamma=1.0, gae_lambda=0.95):
    rewards = rewards.detach()
    values = values.detach()
    bootstrap_values = bootstrap_values.detach()
    advantages = torch.zeros_like(values)
    gae = torch.zeros(values.size(0), dtype=values.dtype, device=values.device)
    seq_len = values.size(1)
    for t in range(seq_len - 1, -1, -1):
        is_valid = completion_mask[:, t]
        if t + 1 < seq_len:
            has_next = completion_mask[:, t + 1]
            next_value = torch.where(has_next, values[:, t + 1], bootstrap_values)
            next_gae = torch.where(has_next, gae, torch.zeros_like(gae))
        else:
            next_value = bootstrap_values
            next_gae = torch.zeros_like(gae)
        delta = rewards[:, t] + gamma * next_value - values[:, t]
        gae = torch.where(is_valid, delta + gamma * gae_lambda * next_gae, torch.zeros_like(gae))
        advantages[:, t] = gae
    returns = torch.where(completion_mask, advantages + values, torch.zeros_like(values))
    return advantages, returns

def ppo_loss(logp, old_logp, values, returns, advantages, completion_mask, *, clip_eps=0.2, value_coef=0.5, ref_logp=None, kl_coef=0.0):
    if value_coef < 0:
        raise ValueError("value_coef must be nonnegative")
    if kl_coef < 0:
        raise ValueError("kl_coef must be nonnegative")
    if kl_coef > 0 and ref_logp is None:
        raise ValueError("ref_logp is required when kl_coef > 0")
    advantage = advantages.detach()
    log_ratio = logp - old_logp.detach()
    ratio = log_ratio.masked_fill(~completion_mask, 0.0).exp()
    clipped_ratio = ratio.clamp(1 - clip_eps, 1 + clip_eps)
    per_token_pg = -torch.minimum(ratio * advantage, clipped_ratio * advantage)
    if kl_coef > 0:
        z = (ref_logp.detach() - logp).masked_fill(~completion_mask, 0.0)
        per_token_pg = per_token_pg + kl_coef * kl_k3(z)
    per_token_pg = per_token_pg.masked_fill(~completion_mask, 0.0)
    per_token_vf = (0.5 * (values - returns.detach()) ** 2).masked_fill(~completion_mask, 0.0)
    valid_tokens = completion_mask.sum().clamp(1)
    policy_loss = per_token_pg.sum() / valid_tokens
    value_loss = per_token_vf.sum() / valid_tokens
    return policy_loss + value_coef * value_loss



