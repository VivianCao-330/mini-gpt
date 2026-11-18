"""Post-training algorithms. SFT supervises answer tokens and EOS."""

import torch
from torch.nn import functional as F


IGNORE_LABEL = -100


def sft_example(prompt_ids, answer_ids, eos):
    """Build one causal LM example from a nonempty prompt and an answer.

    For prompt [P1, P2] and answer [A1, A2], the input is
    [P1, P2, A1, A2] and the targets are [-100, A1, A2, EOS].
    """
    sequence = torch.tensor([*prompt_ids, *answer_ids, eos], dtype=torch.long)
    input_ids = sequence[:-1]
    target_ids = sequence[1:].clone()

    # P2 stays supervised because its target is A1.
    prompt_target_count = len(prompt_ids) - 1
    target_ids[:prompt_target_count] = IGNORE_LABEL
    return input_ids, target_ids


def sft_loss(logits, targets):
    """Score [batch, time, vocab] logits against [batch, time] targets.

    The caller divides the CE sum by the answer-token count. Evaluation
    accumulates both across batches before dividing.
    """
    scores_per_token = logits.flatten(0, 1)
    target_per_token = targets.flatten()
    loss_sum = F.cross_entropy(
        scores_per_token,
        target_per_token,
        ignore_index=IGNORE_LABEL,
        reduction="sum",
    )
    answer_tokens = (target_per_token != IGNORE_LABEL).sum().item()
    return loss_sum, answer_tokens
