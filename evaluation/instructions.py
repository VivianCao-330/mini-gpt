"""Answer-token CE and fixed-prompt sampling for instruction evaluation."""

import torch

from dataset.instructions import batch, prompt_text
from inference.generate import generate
from posttraining.algorithms import sft_loss


@torch.inference_mode()
def evaluate(model, examples, eos, device, batch_size):
    model.eval()
    total_loss, total_answer_tokens = 0.0, 0
    for offset in range(0, len(examples), batch_size):
        input_ids, targets = batch(examples[offset:offset + batch_size], eos, device)
        loss_sum, answer_tokens = sft_loss(model(input_ids), targets)
        total_loss += loss_sum.item()
        total_answer_tokens += answer_tokens
    return {
        "answer_ce": total_loss / total_answer_tokens,
        "answer_tokens": total_answer_tokens,
        "examples": len(examples),
    }


@torch.inference_mode()
def sample(model, encoder, vocab, eos, questions, context, device):
    model.eval()
    outputs = []
    for question in questions:
        prompt_ids = encoder.encode(prompt_text(question))
        input_ids = torch.tensor([prompt_ids], device=device)
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            torch.manual_seed(42)
            generated_ids = generate(
                model, input_ids, max_new_tokens=24, context_window=context,
                eos_id=eos, temperature=0.8,
            )
        answer_ids = generated_ids[0, len(prompt_ids):].tolist()
        answer_bytes = b"".join(vocab[token_id] for token_id in answer_ids if token_id != eos)
        outputs.append({
            "question": question,
            "answer": answer_bytes.decode("utf-8", errors="replace"),
            "stopped_at_eos": answer_ids[-1] == eos,
        })
    return outputs
