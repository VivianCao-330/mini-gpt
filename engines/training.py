"""Training steps, batching and explicit recipe utilities."""
import math

import torch

from dataset.language_model_loader import batch as batch  # Public training API.
from utils.profiling import region as region  # Public profiling API.


def optimizer_step(optimizer, losses, *, after_backward=None):
    """One update from loss contributions already normalized by the caller."""
    optimizer.zero_grad(set_to_none=True)
    count = 0
    is_cuda = False
    for value in losses:
        count += 1
        is_cuda = value.is_cuda
        with region('backward', is_cuda):
            value.backward()
    if count == 0:
        raise ValueError("losses must yield at least one loss")
    with region('optimizer', is_cuda):
        if after_backward is not None:
            after_backward()
        optimizer.step()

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
    if warmup_steps < 0 or total_steps < 1:
        raise ValueError("warmup_steps must be nonnegative and total_steps positive")
    if warmup_steps > 0 and step <= warmup_steps:
        fraction = step / warmup_steps
        return peak_lr * fraction
    if total_steps <= warmup_steps:
        return min_lr
    progress = min(1.0, max(0.0, (step - warmup_steps) / (total_steps - warmup_steps)))
    cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (peak_lr - min_lr) * cosine_decay


@torch.no_grad()
def clip_gradients(parameters, max_norm):
    if max_norm <= 0:
        raise ValueError("max_norm must be positive")
    parameters = [p for p in parameters if p.grad is not None]
    if not parameters:
        return
    torch.nn.utils.clip_grad_norm_(parameters, max_norm, error_if_nonfinite=True)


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

def make_next_batch(loader, device):
    batches=iter(loader)
    def next_batch():
        return tuple(tensor.to(device) for tensor in next(batches))
    return next_batch


def training_steps(model, optimizer, steps, next_batch, loss_fn, *,
                   nonfinite_error, before_step=None, after_backward=None,
                   use_bf16=False, accumulation_steps=1, next_update=None):
    """Yield (update number, detached mean loss report) after each update.

    The caller owns the recipe: optimizer, batching, loss, schedule, clipping,
    evaluation cadence and checkpoint policy. loss_fn may return a scalar loss
    or (loss, diagnostics). By default, next_batch supplies accumulation_steps
    equally weighted microbatches per update. Alternatively, set next_batch
    to None and supply next_update, which yields (inputs, weight) pairs for
    one update with weights summing to one. Clipping and scheduling run once per update.
    """
    if type(accumulation_steps) is not int or accumulation_steps < 1:
        raise ValueError("accumulation_steps must be a positive integer")
    if next_update is None:
        def next_update():
            for _ in range(accumulation_steps):
                yield next_batch(), 1.0 / accumulation_steps
    elif next_batch is not None or accumulation_steps != 1:
        raise ValueError("next_update supplies its own batches and weights")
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
        report = None

        def losses():
            nonlocal report
            for inputs, weight in next_update():
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    result = loss_fn(model, *inputs)
                value = result[0] if isinstance(result, tuple) else result
                if not torch.isfinite(value):
                    optimizer.zero_grad(set_to_none=True)
                    raise nonfinite_error(step)
                yield value * weight
                report = accumulate_report(report, result, weight)

        optimizer_step(optimizer, losses(), after_backward=after_backward)
        yield step, report
