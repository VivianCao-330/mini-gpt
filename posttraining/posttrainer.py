import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from engines.training import training_steps, make_next_batch
from posttraining.algorithms import (
    IGNORE_LABEL,
    PolicyWithValueHead,
    collate_next_token,
    completion_example,
    compute_gae,
    dpo_loss,
    dr_grpo_advantages,
    dr_grpo_policy_loss,
    group_advantages,
    grpo_policy_loss,
    opd_loss,
    ppo_loss,
    rloo_advantages,
    rloo_policy_loss,
    sapo_policy_loss,
    token_logprobs,
)
from inference.generate import generate
#防御性地确认一下他俩不会真的share parameters, despite starting with the same parameters
def _assert_distinct_model(policy, other, *, label="reference"):
    policy_param_ids={id(param) for param in policy.parameters()}
    if policy is other or any(id(param) in policy_param_ids for param in other.parameters()):#is无法区别shallow copy(还是同一块内存）and deepcopy
        raise ValueError(f"{label} model must not share parameters with the policy")

class PostTrainingTrainer:
    def __init__(self, model, optimizer, *, nonfinite_error=FloatingPointError):
        self.model=model
        self.optimizer=optimizer
        self.device=next(model.parameters()).device
        self.nonfinite_error=nonfinite_error
    #接下来are 模板方法模式
    def make_steps(self):
        raise NotImplementedError
    def loss_fn(self, policy, *batch):
        raise NotImplementedError
    def fit(self):
        steps, next_batch=self.make_steps()
        return training_steps(self.model, self.optimizer, steps, next_batch, self.loss_fn, nonfinite_error=self.nonfinite_error)

class DPOTrainer(PostTrainingTrainer):
    def __init__(self, model, ref_model, optimizer, examples, *, eos, batch_size=2, beta=0.1, shuffle=True, nonfinite_error=FloatingPointError):
        super().__init__(model, optimizer, nonfinite_error=nonfinite_error)
        _assert_distinct_model(model, ref_model, label="DPO reference")
        self.ref_model=ref_model.to(self.device)
        self.ref_model.requires_grad_(False)
        self.examples=examples
        self.eos=eos
        self.batch_size=batch_size
        self.beta=beta
        self.shuffle=shuffle
    def _collate_pairs(self, pairs):
        rows=[
            completion_example(prompt, answer, self.eos)[:2]
            for prompt, chosen, rejected in pairs
            for answer in (chosen, rejected)
        ]
        return collate_next_token(rows, eos=self.eos)
    def _pair_scores(self, policy, inputs, targets):
        scores=token_logprobs(policy(inputs),targets,targets!=IGNORE_LABEL).sum(-1)
        return scores[::2],scores[1::2]
    def make_steps(self):
        self.ref_model.eval()
        loader=DataLoader(self.examples, batch_size=self.batch_size, shuffle=self.shuffle, collate_fn=self._collate_pairs)
        return len(loader), make_next_batch(loader, self.device)
    def loss_fn(self, policy, inputs, targets):
        chosen, rejected=self._pair_scores(policy, inputs, targets)
        with torch.no_grad():
            ref_chosen, ref_rejected=self._pair_scores(self.ref_model, inputs, targets)
        return dpo_loss(chosen, rejected, ref_chosen, ref_rejected, beta=self.beta)

class RolloutTrainer(PostTrainingTrainer):
    compute_old_logp = True

    def __init__(self, model, optimizer, prompts, *, eos, group_size=4, max_new_tokens=16, batch_size=2, shuffle=True, update_epochs=1, nonfinite_error=FloatingPointError):
        super().__init__(model, optimizer, nonfinite_error=nonfinite_error)
        if group_size < 1 or max_new_tokens < 1:
            raise ValueError("group_size and max_new_tokens must be at least 1")
        if update_epochs < 1:
            raise ValueError("update_epochs must be at least 1")
        self.prompts = prompts
        self.eos = eos
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.group_size = group_size
        self.max_new_tokens = max_new_tokens
        self.update_epochs = update_epochs

    def _policy_model(self):
        return self.model

    def _sample_rollout(self, prompt_batch):
        policy = self._policy_model()
        was_training = self.model.training
        self.model.eval()
        rows, completions = [], []
        try:
            with torch.no_grad():
                for prompt in prompt_batch:
                    prompt_ids = torch.tensor([prompt], dtype=torch.long, device=self.device)
                    group = [generate(policy, prompt_ids, self.max_new_tokens, eos_id=self.eos, temperature=1.0)[0, len(prompt):].tolist() for _ in range(self.group_size)]
                    completions.append(group)
                    rows.extend(completion_example(prompt, c, self.eos, append_eos=False)[:2] for c in group)
                inputs, targets = collate_next_token(rows, eos=self.eos)
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                mask = targets != IGNORE_LABEL
                old_logp = token_logprobs(policy(inputs), targets, mask).detach() if self.compute_old_logp else None
        finally:
            self.model.train(was_training)
        return prompt_batch, completions, inputs, targets, mask, old_logp

    def _build_batch(self, prompt_batch):
        return self._sample_rollout(prompt_batch)

    def make_steps(self):
        loader = DataLoader(self.prompts, batch_size=self.batch_size, shuffle=self.shuffle, collate_fn=list)
        batches = iter(loader)
        cached = None
        remaining = 0

        def next_batch():
            nonlocal cached, remaining
            if remaining == 0:
                cached = self._build_batch(next(batches))
                remaining = self.update_epochs
            remaining -= 1
            return cached

        return len(loader) * self.update_epochs, next_batch

class GRPOTrainer(RolloutTrainer):
    def __init__(self, model, optimizer, prompts, reward_fn, *, eos, group_size=4, max_new_tokens=16, batch_size=2, shuffle=True, update_epochs=1, clip_eps=0.2, ref_model=None, kl_coef=0.0):
        super().__init__(model, optimizer, prompts, eos=eos, group_size=group_size, max_new_tokens=max_new_tokens, batch_size=batch_size, shuffle=shuffle, update_epochs=update_epochs)
        if kl_coef < 0:
            raise ValueError("kl_coef must be nonnegative")
        if kl_coef > 0 and ref_model is None:
            raise ValueError("ref_model is required when kl_coef > 0")
        if ref_model is not None:
            _assert_distinct_model(model, ref_model, label="GRPO reference")
            ref_model = ref_model.to(self.device).eval()
            ref_model.requires_grad_(False)
        self.reward_fn = reward_fn
        self.clip_eps = clip_eps
        self.ref_model = ref_model
        self.kl_coef = kl_coef

    def _rewards(self, prompts, completions):
        return torch.tensor([[float(self.reward_fn(p, c)) for c in group] for p, group in zip(prompts, completions)], dtype=torch.float32, device=self.device)

    def _advantages(self, rewards):
        return group_advantages(rewards)

    def _ref_logp(self, inputs, targets, mask):
        if self.kl_coef == 0:
            return None
        self.ref_model.eval()
        with torch.no_grad():
            return token_logprobs(self.ref_model(inputs), targets, mask).detach()

    def _build_batch(self, prompt_batch):
        prompts, completions, inputs, targets, mask, old_logp = self._sample_rollout(prompt_batch)
        advantages = self._advantages(self._rewards(prompts, completions))
        ref_logp = self._ref_logp(inputs, targets, mask)
        return inputs, targets, mask, old_logp, advantages, ref_logp

    def loss_fn(self, policy, inputs, targets, mask, old_logp, advantages, ref_logp):
        logp = token_logprobs(policy(inputs), targets, mask)
        return grpo_policy_loss(logp, old_logp, advantages, mask, clip_eps=self.clip_eps, ref_logp=ref_logp, kl_coef=self.kl_coef)

class DrGRPOTrainer(GRPOTrainer):
    def _advantages(self, rewards):
        return dr_grpo_advantages(rewards)

    def loss_fn(self, policy, inputs, targets, mask, old_logp, advantages, ref_logp):
        logp = token_logprobs(policy(inputs), targets, mask)
        return dr_grpo_policy_loss(logp, old_logp, advantages, mask, max_completion_tokens=self.max_new_tokens, clip_eps=self.clip_eps, ref_logp=ref_logp, kl_coef=self.kl_coef)

class SAPOTrainer(GRPOTrainer):
    def __init__(self, model, optimizer, prompts, reward_fn, *, eos, group_size=4, max_new_tokens=16, batch_size=2, shuffle=True, update_epochs=1, tau_pos=1.0, tau_neg=1.05, ref_model=None, kl_coef=0.0):
        super().__init__(model, optimizer, prompts, reward_fn, eos=eos, group_size=group_size, max_new_tokens=max_new_tokens, batch_size=batch_size, shuffle=shuffle, update_epochs=update_epochs, ref_model=ref_model, kl_coef=kl_coef)
        if tau_pos <= 0 or tau_neg <= 0:
            raise ValueError("tau_pos and tau_neg must be positive")
        self.tau_pos = tau_pos
        self.tau_neg = tau_neg

    def loss_fn(self, policy, inputs, targets, mask, old_logp, advantages, ref_logp):
        logp = token_logprobs(policy(inputs), targets, mask)
        return sapo_policy_loss(logp, old_logp, advantages, mask, tau_pos=self.tau_pos, tau_neg=self.tau_neg, ref_logp=ref_logp, kl_coef=self.kl_coef)

class RLOOTrainer(RolloutTrainer):
    compute_old_logp = False

    def __init__(self, model, optimizer, prompts, reward_fn, *, eos, group_size=4, max_new_tokens=16, batch_size=2, shuffle=True):
        if group_size < 2:
            raise ValueError("RLOO requires group_size >= 2")
        super().__init__(model, optimizer, prompts, eos=eos, group_size=group_size, max_new_tokens=max_new_tokens, batch_size=batch_size, shuffle=shuffle)
        self.reward_fn = reward_fn

    def _build_batch(self, prompt_batch):
        prompts, completions, inputs, targets, mask, _ = self._sample_rollout(prompt_batch)
        rewards = torch.tensor([[float(self.reward_fn(p, c)) for c in group] for p, group in zip(prompts, completions)], dtype=torch.float32, device=self.device)
        advantages = rloo_advantages(rewards)
        return inputs, targets, mask, advantages

    def loss_fn(self, policy, inputs, targets, mask, advantages):
        logp = token_logprobs(policy(inputs), targets, mask)
        return rloo_policy_loss(logp, advantages, mask)

class OPDTrainer(RolloutTrainer):
    compute_old_logp = False

    def __init__(self, model, teacher_model, optimizer, prompts, *, eos, group_size=1, max_new_tokens=16, batch_size=2, shuffle=True):
        super().__init__(model, optimizer, prompts, eos=eos, group_size=group_size, max_new_tokens=max_new_tokens, batch_size=batch_size, shuffle=shuffle)
        _assert_distinct_model(model, teacher_model, label="OPD teacher")
        if hasattr(model, "lm_head") and hasattr(teacher_model, "lm_head") and model.lm_head.out_features != teacher_model.lm_head.out_features:
            raise ValueError("OPD teacher and student must share the same vocabulary size")
        self.teacher_model = teacher_model.to(self.device).eval()
        self.teacher_model.requires_grad_(False)

    def _build_batch(self, prompt_batch):
        _, _, inputs, _, mask, _ = self._sample_rollout(prompt_batch)
        return inputs, mask

    def loss_fn(self, policy, inputs, mask):
        student_logits = policy(inputs)
        self.teacher_model.eval()
        with torch.no_grad():
            teacher_logits = self.teacher_model(inputs)
        return opd_loss(student_logits, teacher_logits, mask)

class PPOTrainer(RolloutTrainer):
    def __init__(self, model, optimizer, prompts, reward_fn, *, eos, group_size=2, max_new_tokens=16, batch_size=2, shuffle=True, update_epochs=1, clip_eps=0.2, value_coef=0.5, gamma=1.0, gae_lambda=0.95, bootstrap_on_truncation=False, ref_model=None, kl_coef=0.0):
        if not isinstance(model, PolicyWithValueHead):
            raise TypeError("PPOTrainer requires a PolicyWithValueHead model")
        super().__init__(model, optimizer, prompts, eos=eos, group_size=group_size, max_new_tokens=max_new_tokens, batch_size=batch_size, shuffle=shuffle, update_epochs=update_epochs)
        if value_coef < 0 or kl_coef < 0:
            raise ValueError("value_coef and kl_coef must be nonnegative")
        if kl_coef > 0 and ref_model is None:
            raise ValueError("ref_model is required when kl_coef > 0")
        if ref_model is not None:
            _assert_distinct_model(model.policy, ref_model, label="PPO reference")
            ref_model = ref_model.to(self.device).eval()
            ref_model.requires_grad_(False)
        self.reward_fn = reward_fn
        self.clip_eps = clip_eps
        self.value_coef = value_coef
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.bootstrap_on_truncation = bootstrap_on_truncation
        self.ref_model = ref_model
        self.kl_coef = kl_coef

    def _policy_model(self):
        return self.model.policy

    def _build_batch(self, prompt_batch):
        prompts, completions, inputs, targets, mask, old_logp = self._sample_rollout(prompt_batch)
        full_seqs = [torch.tensor([*prompt, *completion], dtype=torch.long) for prompt, group in zip(prompts, completions) for completion in group]
        full_lengths = torch.tensor([len(seq) for seq in full_seqs], dtype=torch.long, device=self.device)
        full_tokens = pad_sequence(full_seqs, batch_first=True, padding_value=self.eos).to(self.device)
        terminated = torch.tensor([completion[-1:] == [self.eos] for group in completions for completion in group], dtype=torch.bool, device=self.device)
        scalar_rewards = torch.tensor([float(self.reward_fn(prompt, completion)) for prompt, group in zip(prompts, completions) for completion in group], dtype=torch.float32, device=self.device)

        was_training = self.model.training
        self.model.eval()
        try:
            with torch.no_grad():
                _, full_values = self.model(full_tokens)
                old_values = full_values[:, :-1].detach()
                row_idx = torch.arange(full_tokens.size(0), device=self.device)
                terminal_values = full_values[row_idx, full_lengths - 1].detach()
        finally:
            self.model.train(was_training)

        if self.bootstrap_on_truncation:
            bootstrap_values = torch.where(terminated, torch.zeros_like(terminal_values), terminal_values)
        else:
            bootstrap_values = torch.zeros_like(terminal_values)

        token_rewards = torch.zeros_like(old_values)
        token_rewards[row_idx, full_lengths - 2] = scalar_rewards
        advantages, returns = compute_gae(token_rewards, old_values, mask, bootstrap_values, gamma=self.gamma, gae_lambda=self.gae_lambda)
        ref_logp = None
        if self.kl_coef > 0:
            self.ref_model.eval()
            with torch.no_grad():
                ref_logp = token_logprobs(self.ref_model(inputs), targets, mask).detach()
        return inputs, targets, mask, old_logp, advantages, returns, ref_logp

    def loss_fn(self, actor_critic, inputs, targets, mask, old_logp, advantages, returns, ref_logp):
        logits, values = actor_critic(inputs)
        logp = token_logprobs(logits, targets, mask)
        return ppo_loss(logp, old_logp, values, returns, advantages, mask, clip_eps=self.clip_eps, value_coef=self.value_coef, ref_logp=ref_logp, kl_coef=self.kl_coef)
