import json
from functools import partial
from itertools import islice
from math import ceil
from pathlib import Path

from torch.utils.data import DataLoader
from engines.losses import loss
from engines.training import make_next_batch, training_steps
from posttraining.algorithms import IGNORE_LABEL, collate_next_token, sft_example


def _make_next_update(loader, device, accumulation_steps):
    batches = iter(loader)

    def next_update():
        microbatches = list(islice(batches, accumulation_steps))
        counts = [(targets != IGNORE_LABEL).sum().item() for _, targets in microbatches]
        total = sum(counts)
        for (inputs, targets), count in zip(microbatches, counts):
            yield (inputs.to(device), targets.to(device)), count / total

    return next_update


def run(model, optimizer, path, encoder, eos, *, batch_size=2, accumulation_steps=1):
    """Yield training loss per update. batch_size is the number of examples per forward pass."""
    if type(accumulation_steps) is not int or accumulation_steps < 1:
        raise ValueError("accumulation_steps must be a positive integer")
    device = next(model.parameters()).device
    examples = []
    for line in Path(path).read_text().splitlines():
        row = json.loads(line)
        prompt = encoder.encode(f"User: {row['question'].strip()}\nAssistant: ")
        answer = encoder.encode(f"{row['answer'].strip()}\n")
        examples.append(sft_example(prompt, answer, eos))
    loader = DataLoader(examples, batch_size=batch_size, shuffle=True, collate_fn=partial(collate_next_token, eos=eos))
    next_update = None
    if accumulation_steps == 1:
        next_batch, loss_fn = make_next_batch(loader, device), loss
    else:
        next_batch, loss_fn = None, partial(loss, fp32_ce=True)
        next_update = _make_next_update(loader, device, accumulation_steps)
    return training_steps(
        model,
        optimizer,
        ceil(len(loader) / accumulation_steps),
        next_batch,
        loss_fn,
        nonfinite_error=FloatingPointError,
        next_update=next_update,
    )
