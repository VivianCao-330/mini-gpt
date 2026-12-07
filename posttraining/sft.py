import json
from pathlib import Path
from functools import partial
from torch.utils.data import DataLoader
from engines.losses import loss
from engines.training import training_steps, make_next_batch
from posttraining.algorithms import sft_example, collate_next_token


def run(model, optimizer, path, encoder, eos, *, batch_size=2):
    device = next(model.parameters()).device
    examples = []
    for line in Path(path).read_text().splitlines():
        row = json.loads(line)
        prompt = encoder.encode(f"User: {row['question'].strip()}\nAssistant: ")
        answer = encoder.encode(f"{row['answer'].strip()}\n")
        examples.append(sft_example(prompt, answer, eos))
    loader = DataLoader(examples, batch_size=batch_size, shuffle=True, collate_fn=partial(collate_next_token, eos=eos))
    #partial could be replaced by:
    #def collate_fn(batch):
    #   return collate_next_token(batch,eos=eos)
    next_batch=make_next_batch(loader,device)
    return training_steps(
        model,
        optimizer,
        len(loader),
        next_batch,
        loss,
        nonfinite_error=FloatingPointError,
    )
