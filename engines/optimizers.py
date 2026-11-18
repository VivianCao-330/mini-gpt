"""Project Muon + AdamW recipe, exposed through the training-loop interface.

The numerical Muon implementation and its original license are in muon.py.
"""
import math

import torch

from .muon import SingleDeviceMuon


class HybridOptimizer:
    """Muon for blocks.* matrices; AdamW for all remaining parameters.

This preserves the established partition, including AdamW for auxiliary MTP
parameters. All trainable parameters must belong to exactly one group.
"""

    def __init__(self, model, *, muon_lr, aux_lr, weight_decay=0.01,
                 betas=(0.9, 0.95), rope_no_decay=False):
        if any(not math.isfinite(lr) or lr <= 0 for lr in (muon_lr, aux_lr)):
            raise ValueError("Muon and auxiliary AdamW learning rates must be positive and finite")
        named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        groups = {name: [] for name in ("muon", "adamw_matrix", "adamw_vector")}
        self.partition = {}
        for name, param in named:
            no_decay = rope_no_decay and name.endswith(("rope.inv_freq", "rope.log_scale"))
            if name.startswith("blocks.") and param.ndim == 2 and not no_decay:
                kind = "muon"
            else:
                kind = "adamw_matrix" if param.ndim >= 2 and not no_decay else "adamw_vector"
            groups[kind].append(param)
            self.partition[name] = kind
        assigned = [id(p) for params in groups.values() for p in params]
        if len(assigned) != len(named) or len(set(assigned)) != len(named):
            raise ValueError("Optimizer partition must cover each trainable parameter exactly once")
        self.optimizers = [
            SingleDeviceMuon(groups["muon"], lr=muon_lr, momentum=0.95,
                             weight_decay=weight_decay),
            torch.optim.AdamW([
                dict(params=groups["adamw_matrix"], weight_decay=weight_decay),
                dict(params=groups["adamw_vector"], weight_decay=0.0),
            ], lr=aux_lr, betas=betas, eps=1e-8,
                fused=next(model.parameters()).is_cuda),
        ]
        for kind, group in zip(groups, self.param_groups):
            group["group_name"] = kind
            group["peak_lr"] = group["lr"]

    @property
    def param_groups(self):
        return [group for optimizer in self.optimizers for group in optimizer.param_groups]

    def zero_grad(self, **kwargs):
        for optimizer in self.optimizers:
            optimizer.zero_grad(**kwargs)

    def step(self):
        for optimizer in self.optimizers:
            optimizer.step()

    def state_dict(self):
        return dict(optimizers=[o.state_dict() for o in self.optimizers],
                    partition=self.partition)

    def load_state_dict(self, state):
        if (state["partition"] != self.partition
                or len(state["optimizers"]) != len(self.optimizers)):
            raise ValueError("Checkpoint optimizer partition does not match this model")
        for optimizer, saved in zip(self.optimizers, state["optimizers"]):
            optimizer.load_state_dict(saved)
