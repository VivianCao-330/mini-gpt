import torch


def zeropower_via_newtonschulz5(gradient, steps=5):
    """Original Muon matrix iteration, computed in BF16."""
    x = gradient.bfloat16()
    transposed = x.size(-2) > x.size(-1)
    if transposed:
        x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        a = x @ x.mT
        b = -4.7750 * a + 2.0315 * a @ a
        x = 3.4445 * x + b @ x
    return x.mT if transposed else x


class SingleDeviceMuon(torch.optim.Optimizer):
    def __init__(self, params, lr=.02, weight_decay=0, momentum=.95):
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, momentum=momentum))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                state = self.state[parameter]
                if not state:
                    state["momentum_buffer"] = torch.zeros_like(parameter)
                momentum = state["momentum_buffer"]
                momentum.lerp_(parameter.grad, 1 - group["momentum"])
                update = parameter.grad.lerp_(momentum, group["momentum"])
                if update.ndim == 4:
                    update = update.view(len(update), -1)
                update = zeropower_via_newtonschulz5(update)
                update *= max(1, update.size(-2) / update.size(-1))**.5
                parameter.mul_(1 - group["lr"] * group["weight_decay"])
                parameter.add_(update.reshape(parameter.shape), alpha=-group["lr"])
        return loss


class HybridOptimizer:
    """Muon plus AdamW, with optional independent router groups."""
    def __init__(self, model, *, muon_lr, aux_lr, weight_decay=.01,
                 betas=(.9, .95), router_lr=None, router_optimizer="adamw", fused=True):
        groups = {kind: [] for kind in ("muon", "adamw_matrix", "adamw_vector", "router")}
        self.partition = {}
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                continue
            if router_lr is not None and name.endswith(".router.weight"):
                kind = "router"
            elif name.startswith("blocks.") and parameter.ndim == 2:
                kind = "muon"
            else:
                kind = "adamw_matrix" if parameter.ndim >= 2 else "adamw_vector"
            groups[kind].append(parameter)
            self.partition[name] = "router_" + router_optimizer if kind == "router" else kind

        # Keep both existing checkpoint layouts and parameter-group ordering.
        layout = [("muon", ("muon",)), ("adamw", ("adamw_matrix", "adamw_vector"))]
        if router_lr is not None:
            layout = [("muon", ("muon",)), ("adamw", ("adamw_matrix",)),
                      ("adamw", ("adamw_vector",)), (router_optimizer, ("router",))]
        self.optimizers = []
        for algorithm, kinds in layout:
            specs = []
            for kind in kinds:
                if not groups[kind] and router_lr is not None:
                    continue
                lr = router_lr if kind == "router" else muon_lr if kind == "muon" else aux_lr
                specs.append(dict(params=groups[kind], lr=lr, peak_lr=lr, group_name=kind,
                                  weight_decay=0. if kind == "adamw_vector" else weight_decay))
            if not specs:
                continue
            options = dict(lr=specs[0]["lr"], weight_decay=weight_decay)
            if algorithm == "adamw":
                options.update(betas=betas, eps=1e-8, fused=fused and next(model.parameters()).is_cuda)
            optimizer = {"muon": SingleDeviceMuon, "adamw": torch.optim.AdamW}[algorithm](specs, **options)
            self.optimizers.append(optimizer)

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
        return dict(optimizers=[optimizer.state_dict() for optimizer in self.optimizers],
                    partition=self.partition)

    def load_state_dict(self, state):
        if state["partition"] != self.partition or len(state["optimizers"]) != len(self.optimizers):
            raise ValueError("Checkpoint optimizer partition does not match this model")
        for optimizer, saved in zip(self.optimizers, state["optimizers"]):
            optimizer.load_state_dict(saved)
