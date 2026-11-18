"""Training steps, batching and explicit recipe utilities."""
import math

import torch

from dataset.language_model_loader import batch  # Public training API.

# Compatibility for callers of the initial engine module.
def evaluate_batches(model, next_batch, loss_fn, count):
    """Mean scalar loss; leave the model in eval mode, as existing callers do."""
    model.eval()
    with torch.no_grad():
        values = [loss_fn(model, *next_batch()).item() for _ in range(count)]
        return sum(values) / count



def synchronize(device):
    """Finish queued GPU operations before timing."""

    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def get_lr(step, warmup_steps, peak_lr, total_steps, min_lr=0.0):
    if step<=warmup_steps:
        fraction=step/warmup_steps
        return peak_lr*fraction
    else:
        progress=(step-warmup_steps)/(total_steps-warmup_steps)
        cosine_decay=0.5*(1+math.cos(math.pi*progress))
        return min_lr+(peak_lr-min_lr)*cosine_decay


@torch.no_grad()
def clip_gradients(parameters, max_norm):
    parameters=list(parameters)
    if max_norm <= 0:
        raise ValueError("max_norm must be positive")
    squared_norm=0.0
    for p in parameters:
        if p.grad is not None:
            squared_norm += (p.grad ** 2).sum().item()
    total_norm=math.sqrt(squared_norm)
    if not math.isfinite(total_norm):
        raise RuntimeError("Non-finite gradient norm")
    if total_norm>max_norm:
        clip_coef=max_norm/(total_norm+1e-6)
        for p in parameters:
            if p.grad is not None:
                p.grad.mul_(clip_coef)


def accumulate_report(total, result, weight):
    """Average nested tensor diagnostics without retaining autograd graphs."""
    if isinstance(result, torch.Tensor):
        contribution = result.detach() * weight
        return contribution if total is None else total + contribution
    if isinstance(result, dict):
        return {key: accumulate_report(None if total is None else total[key], value, weight)
                for key, value in result.items()}
    if isinstance(result, (list, tuple)):
        values = [accumulate_report(None if total is None else total[i], value, weight)
                  for i, value in enumerate(result)]
        return tuple(values) if isinstance(result, tuple) else values
    raise TypeError("Loss reports must contain tensors, dicts, lists or tuples")


def training_steps(model, optimizer, steps, next_batch, loss_fn, *,
                   nonfinite_error, before_step=None, after_backward=None,
                   use_bf16=False, accumulation_steps=1):
    """Yield (update number, detached mean loss report) after each update.

    The caller owns the recipe: optimizer, batching, loss, schedule, clipping,
    evaluation cadence and checkpoint policy. loss_fn may return a scalar loss
    or (loss, diagnostics). Microbatches must have equally weighted mean losses
    (as with our fixed-size, fixed-length token windows). Clipping and scheduling
    run once per optimizer update, not once per microbatch.
    """
    if type(accumulation_steps) is not int or accumulation_steps < 1:
        raise ValueError("accumulation_steps must be a positive integer")
    if use_bf16:
        device=next(model.parameters()).device
        if device.type!="cuda":
            raise ValueError("This BF16 training mode requires a CUDA GPU.")
        if not torch.cuda.is_bf16_supported():
            raise ValueError("This GPU doesn't support BF16.")
    for step in range(1, steps + 1):
        model.train()
        if before_step is not None:
            before_step(step)
        optimizer.zero_grad(set_to_none=True)
        report = None
        for _ in range(accumulation_steps):
            inputs = next_batch()
            with torch.autocast(device_type="cuda",dtype=torch.bfloat16,enabled=use_bf16):
                result = loss_fn(model, *inputs)
            value = result[0] if isinstance(result, tuple) else result
            if not torch.isfinite(value):
                optimizer.zero_grad(set_to_none=True)
                raise nonfinite_error(step)
            (value / accumulation_steps).backward()
            report = accumulate_report(report, result, 1.0 / accumulation_steps)
        if after_backward is not None:
            after_backward()
        optimizer.step()
        yield step, report
