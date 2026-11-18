"""Run a one-pass, answer-only SFT experiment from a PretrainingGPT checkpoint."""

import argparse
import json
import math
import platform
import random
import time
from pathlib import Path

import torch

from dataset import instructions
from dataset.instructions import batch, read_examples
from dataset.instructions import prompt_text as prompt_text  # Used by the archived baseline.
from engines.checkpoints import require_resumable, sha256
from evaluation import instructions as instruction_eval
from evaluation.instructions import evaluate, sample
from posttraining import algorithms
from pretraining.model import PretrainingGPT
from tokenization.tokenizer import BPEEncoder, build_vocab, load_tokenizer


def run(args):
    validate_args(args)
    latest_checkpoint = args.output / "checkpoint_latest.pt"
    final_checkpoint = args.output / "final.pt"
    if final_checkpoint.exists() or (latest_checkpoint.exists() and not args.resume):
        raise FileExistsError("Existing run output. Use a fresh directory or --resume for rolling state.")
    if args.resume and not latest_checkpoint.is_file():
        raise FileNotFoundError(f"Rolling checkpoint missing: {latest_checkpoint}")

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    merges = load_tokenizer(args.tokenizer)
    encoder = BPEEncoder(merges)
    vocab = build_vocab(merges)
    eos_id = len(vocab)
    seen_questions = set()
    training_examples = read_examples(args.train, encoder, eos_id, args.context, seen_questions)
    validation_examples = read_examples(args.eval, encoder, eos_id, args.context, seen_questions)
    if len(training_examples) != args.steps * args.batch_size:
        raise ValueError("The one-pass pilot requires exactly steps × batch-size examples")
    generation_questions = json.loads(args.prompts.read_text())

    model, base = load_base_model(args.checkpoint, device, eos_id + 1, args.context)
    run_metadata = describe_run(args, base["config"])
    generation_context = base["config"]["context_length"]
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.95),
        weight_decay=0.01, foreach=False,
    )

    args.output.mkdir(parents=True, exist_ok=True)
    if args.resume:
        progress = restore_progress(latest_checkpoint, model, optimizer, device, run_metadata)
    else:
        before = evaluate(model, validation_examples, eos_id, device, args.batch_size)
        before_samples = sample(
            model, encoder, vocab, eos_id, generation_questions, generation_context, device,
        )
        progress = {
            "step": 0,
            "tokens": 0,
            "metrics": [],
            "before": before,
            "before_samples": before_samples,
        }
        print(json.dumps({"before": before}), flush=True)

    # A fixed order lets the saved step double as the data cursor.
    example_order = list(range(len(training_examples)))
    random.Random(args.seed).shuffle(example_order)

    model.train()
    for step in range(progress["step"] + 1, args.steps + 1):
        started_at = time.perf_counter()
        batch_start = (step - 1) * args.batch_size
        batch_indices = example_order[batch_start:batch_start + args.batch_size]
        batch_examples = [training_examples[index] for index in batch_indices]
        input_ids, targets = batch(batch_examples, eos_id, device)
        training_ce, answer_tokens = train_update(model, optimizer, input_ids, targets)

        progress["step"] = step
        progress["tokens"] += answer_tokens
        row = {
            "step": step,
            "answer_tokens": progress["tokens"],
            "training_ce": training_ce,
            "lr": args.lr,
            "seconds": time.perf_counter() - started_at,
        }
        progress["metrics"].append(row)
        print(json.dumps(row), flush=True)

        if step % args.save_every == 0 or step == args.steps:
            save_progress(latest_checkpoint, model, optimizer, device, run_metadata, progress)

    optimizer.zero_grad(set_to_none=True)
    after = evaluate(model, validation_examples, eos_id, device, args.batch_size)
    after_samples = sample(
        model, encoder, vocab, eos_id, generation_questions, generation_context, device,
    )
    result = {
        "status": "completed",
        **run_metadata,
        "step": progress["step"],
        "base_step": base["step"],
        "base_tokens": base["tokens"],
        "answer_tokens": progress["tokens"],
        "machine": platform.machine(),
        "torch": str(torch.__version__),
        "before": progress["before"],
        "after": after,
        "metrics": progress["metrics"],
        "before_samples": progress["before_samples"],
        "after_samples": after_samples,
    }
    pending_result = args.output / "result.tmp"
    pending_result.write_text(json.dumps(result, indent=2) + "\n")
    pending_result.replace(args.output / "result.json")
    latest_checkpoint.replace(final_checkpoint)
    print(json.dumps({"after": after}), flush=True)


def validate_args(args):
    if min(args.steps, args.batch_size, args.context, args.save_every, args.threads) < 1:
        raise ValueError("Training counts must be positive")
    if not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("Learning rate must be finite and positive")


def load_base_model(path, device, vocab_size, training_context):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    base_config = checkpoint["config"]
    model_config = base_config["model"]
    if model_config["vocab_size"] != vocab_size or training_context > base_config["context_length"]:
        raise ValueError("Tokenizer size or context budget is incompatible with checkpoint")

    # Assign the saved tensors directly to avoid allocating a second set of model weights.
    with torch.device("meta"):
        model = PretrainingGPT(model_config, backend="sdpa")
    model.load_state_dict(checkpoint["model"], strict=True, assign=True)
    return model.to(device), {
        "config": base_config,
        "step": checkpoint["step"],
        "tokens": checkpoint["tokens"],
    }


def describe_run(args, base_config):
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
        if key != "resume"
    }
    config.update(
        optimizer="AdamW",
        model=base_config["model"],
        context_length=base_config["context_length"],
    )
    input_names = ("checkpoint", "tokenizer", "train", "eval", "prompts")
    identity = {name: sha256(getattr(args, name)) for name in input_names}
    identity["source"] = sha256(Path(__file__))
    identity["posttraining_sources"] = {
        module.__name__: sha256(Path(module.__file__))
        for module in (algorithms, instructions, instruction_eval)
    }
    return {"config": config, "identity": identity}


def train_update(model, optimizer, input_ids, targets):
    optimizer.zero_grad(set_to_none=True)
    logits = model(input_ids)
    loss_sum, answer_tokens = algorithms.sft_loss(logits, targets)
    training_ce = loss_sum / answer_tokens
    training_ce.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return training_ce.item(), answer_tokens


def restore_progress(path, model, optimizer, device, run_metadata):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    require_resumable(checkpoint)
    if any(checkpoint[key] != value for key, value in run_metadata.items()):
        raise ValueError("Resume configuration, inputs or source changed")
    model.load_state_dict(checkpoint["model"], strict=True)
    optimizer.load_state_dict(checkpoint["optimizer"])
    torch.set_rng_state(checkpoint["torch_rng"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(checkpoint["cuda_rng"], device)
    return {
        key: checkpoint[key]
        for key in ("step", "tokens", "metrics", "before", "before_samples")
    }


def save_progress(path, model, optimizer, device, run_metadata, progress):
    checkpoint = {
        **run_metadata,
        **progress,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "torch_rng": torch.get_rng_state(),
    }
    if device.type == "cuda":
        checkpoint["cuda_rng"] = torch.cuda.get_rng_state(device)
    temporary = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "tokenizer", "train", "eval", "prompts", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--context", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--save-every", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--resume", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
