import json
from pathlib import Path
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from engines.losses import loss
from engines.training import training_steps
from posttraining.algorithms import IGNORE_LABEL, sft_example


def run(model, optimizer, path, encoder, eos, *, batch_size=2):
    device = next(model.parameters()).device
    examples = []
    for line in Path(path).read_text().splitlines():
        row = json.loads(line)
        prompt = encoder.encode(f"User: {row['question'].strip()}\nAssistant: ")
        answer = encoder.encode(f"{row['answer'].strip()}\n")
        examples.append(sft_example(prompt, answer, eos))

    def collate(batch):
        inputs, targets = zip(*batch)
        return (
            pad_sequence(inputs, batch_first=True, padding_value=eos),
            pad_sequence(targets, batch_first=True, padding_value=IGNORE_LABEL),
        )

    loader = DataLoader(examples, batch_size=batch_size, shuffle=True, collate_fn=collate)
    batches = iter(loader)

    def next_batch():
        inputs, targets = next(batches)
        return inputs.to(device), targets.to(device)

    return training_steps(
        model,
        optimizer,
        len(loader),
        next_batch,
        loss,
        nonfinite_error=FloatingPointError,
    )
