"""Single-turn instruction records and batching for post-training."""

import json

from torch.nn.utils.rnn import pad_sequence

from posttraining.algorithms import IGNORE_LABEL, sft_example


def prompt_text(question):
    return f"User: {question.strip()}\nAssistant:"


def read_examples(path, encoder, eos, context, seen):
    examples = []
    for line in path.read_text().splitlines():
        row = json.loads(line)
        question = row["question"]
        answer = row["answer"].strip()
        question_key = " ".join(question.casefold().split())
        if not question_key or question_key in seen or not answer:
            raise ValueError(f"Empty answer or duplicate prompt in {path}")
        prompt_ids = encoder.encode(prompt_text(question))
        answer_ids = encoder.encode(" " + answer)
        inputs, targets = sft_example(prompt_ids, answer_ids, eos)
        if len(inputs) > context:
            raise ValueError(f"Example exceeds context limit in {path}")
        seen.add(question_key)
        examples.append((inputs, targets))
    if not examples:
        raise ValueError(f"No examples in {path}")
    return examples


def batch(examples, eos, device):
    inputs, targets = zip(*examples)
    return (
        pad_sequence(inputs, batch_first=True, padding_value=eos).to(device),
        pad_sequence(targets, batch_first=True, padding_value=IGNORE_LABEL).to(device),
    )
