"""Exact project Muon implementation with an explicit router assignment."""
import math
import torch
from engines.muon import SingleDeviceMuon
from engines.optimizers import HybridOptimizer


class Optimizer(HybridOptimizer):
    def __init__(self, model, *, muon_lr, aux_lr, router_lr,
                 router_optimizer='adamw', weight_decay=.01, fused=True):
        if router_optimizer not in ('adamw', 'muon'):
            raise ValueError('router_optimizer must be adamw or muon')
        if any(not math.isfinite(v) or v <= 0 for v in (muon_lr, aux_lr, router_lr)):
            raise ValueError('Learning rates must be finite and positive')
        groups = {key: [] for key in ('muon', 'adamw_matrix', 'adamw_vector', 'router')}
        self.partition = {}
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                continue
            if name.endswith('.router.weight'):
                kind = 'router'
            elif name.startswith('blocks.') and parameter.ndim == 2:
                kind = 'muon'
            else:
                kind = 'adamw_matrix' if parameter.ndim >= 2 else 'adamw_vector'
            groups[kind].append(parameter)
            self.partition[name] = kind if kind != 'router' else 'router_' + router_optimizer
        assigned = [id(p) for values in groups.values() for p in values]
        if len(set(assigned)) != len(assigned) or len(assigned) != len(self.partition):
            raise ValueError('Optimizer coverage error')
        self.optimizers = []
        for kind, params in groups.items():
            if not params:
                continue
            lr = router_lr if kind == 'router' else muon_lr if kind == 'muon' else aux_lr
            decay = 0. if kind == 'adamw_vector' else weight_decay
            if kind == 'muon' or (kind == 'router' and router_optimizer == 'muon'):
                optimizer = SingleDeviceMuon(params, lr=lr, momentum=.95, weight_decay=decay)
            else:
                optimizer = torch.optim.AdamW(params, lr=lr, betas=(.9, .95), eps=1e-8,
                    weight_decay=decay, fused=fused and params[0].is_cuda)
            for group in optimizer.param_groups:
                group.update(group_name=kind, peak_lr=lr)
            self.optimizers.append(optimizer)
