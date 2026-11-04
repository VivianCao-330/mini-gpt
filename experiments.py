
"""Fresh-start, paired GPT experiments with optional MTP.

Existing output directories are never overwritten.
MTP is applied to training only. Validation always measures
main-model next-token cross-entropy.
"""

import argparse
import csv
import hashlib
import json
import platform
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from model import GPT


ROOT = Path(__file__).resolve().parent

MODEL_KEYS = (
    "vocab_size",
    "d_model",
    "n_heads",
    "d_ff",
    "n_layers",
    "use_rope",
    "activation",
    "mtp_block_num",
    "mtp_weight",
)

MOE_DEFAULTS = dict(
    use_moe=False,
    num_selectable_experts=9,
    num_shared_experts=1,
    top_k=2,
    moe_aux_weight=0.01,
)


def moe_model_kwargs(config):
    """Old dense checkpoints need no additional model arguments."""
    if not config.get("use_moe", False):
        return {}
    return {k: config.get(k, default) for k, default in MOE_DEFAULTS.items()}


BASE = dict(
    vocab_size=513,
    d_model=384,
    n_heads=6,
    d_ff=1536,
    n_layers=8,
    use_rope=True,
    activation="relu",
    batch_size=4,
    context_length=128,
    learning_rate=0.0003,
    weight_decay=0.01,
    mtp_block_num=0,
    mtp_weight=0.3,
)

VARIANTS = {
    "baseline_control": {},
    "rope_off": {"use_rope": False},
    "gelu": {"activation": "gelu"},
    "no_weight_decay": {"weight_decay": 0.0},
    "mtp_1": {"mtp_block_num": 1},
    "mtp_2": {"mtp_block_num": 2},
}


def digest(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()


def batch(ids, c, rng, device):
    """Return two consecutive, one-token-shifted windows."""

    T = c["context_length"]
    B = c["batch_size"]

    starts = torch.randint(
        len(ids) - T,
        (B,),
        generator=rng,
    ).tolist()

    x = torch.stack([
        ids[i:i + T]
        for i in starts
    ])

    y = torch.stack([
        ids[i + 1:i + T + 1]
        for i in starts
    ])

    return x.to(device), y.to(device)


def main_loss_from_logits(logits, targets):
    """Cross-entropy over batch and token-position axes."""

    return F.cross_entropy(
        logits.flatten(0, 1),
        targets.flatten(),
    )


def loss(model, x, y, use_mtp=False, return_parts=False):
    """
    When use_mtp=False:
        ordinary main-model next-token loss.

    When use_mtp=True:
        main loss + weighted average MTP auxiliary loss.

    In training mode, enabled MoE adds its weighted load-balancing loss.
    Evaluation excludes this term. return_parts=True returns detached diagnostics.
    """

    mtp_enabled = (
        use_mtp
        and model.mtp_block_num > 0
    )

    moe_enabled = getattr(model, "use_moe", False)
    collect_aux = moe_enabled and model.training
    moe_aux_loss = None

    if not mtp_enabled:
        if collect_aux:
            main_logits, moe_aux_loss = model(x, return_aux_loss=True)
        else:
            main_logits = model(x)

        main_loss = main_loss_from_logits(
            main_logits, y
        )

        total_loss = main_loss

        mtp_loss = main_loss.new_zeros(())
        depth_losses = []

    else:
        # x = [A, B, C, D]
        # y = [B, C, D, E]
        # full_tokens = [A, B, C, D, E]
        full_tokens = torch.cat(
            [x, y[:, -1:]],
            dim=1,
        )

        kwargs = dict(return_mtp=True, full_tokens=full_tokens)
        if collect_aux:
            main_logits, mtp_logits, moe_aux_loss = model(
                x, return_aux_loss=True, **kwargs
            )
        else:
            main_logits, mtp_logits = model(x, **kwargs)

        main_loss = main_loss_from_logits(
            main_logits, y
        )

        depth_losses = []

        for i, logits in enumerate(mtp_logits):
            depth = i + 1

            # Depth 1 targets: [C, D, E]
            # Depth 2 targets: [D, E]
            targets = full_tokens[:, depth + 1:]

            if logits.shape[:2] != targets.shape:
                raise RuntimeError(
                    f"MTP depth {depth}: "
                    f"logits shape {logits.shape[:2]} "
                    f"does not match targets {targets.shape}"
                )

            depth_loss = main_loss_from_logits(
                logits, targets
            )

            depth_losses.append(depth_loss)

        if len(depth_losses) != model.mtp_block_num:
            raise RuntimeError(
                "Incorrect number of MTP logits"
            )

        mtp_loss = torch.stack(
            depth_losses
        ).mean()

        total_loss = (
            main_loss
            + model.mtp_weight * mtp_loss
        )

    if moe_aux_loss is None:
        moe_aux_loss = main_loss.new_zeros(())
    if collect_aux:
        total_loss = total_loss + model.moe_aux_weight * moe_aux_loss

    if not return_parts:
        return total_loss

    parts = {
        "main_loss": main_loss.detach(),
        "mtp_loss": mtp_loss.detach(),
        "moe_aux_loss": moe_aux_loss.detach(),
        "depth_losses": [
            item.detach() for item in depth_losses
        ],
    }

    return total_loss, parts


def synchronize(device):
    """Finish queued GPU operations before timing."""

    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def run(args, variant, data, hashes, device):
    c = dict(
        BASE,
        **VARIANTS[variant],
        seed=args.seed,
        max_steps=args.steps,
        eval_interval=args.eval_interval,
        eval_batches=args.eval_batches,
    )

    if args.tiny:
        c.update(
            d_model=32,
            n_heads=4,
            d_ff=128,
            n_layers=2,
            batch_size=2,
            context_length=16,
        )

    if getattr(args, "use_moe", False):
        c.update({k: getattr(args, k, v) for k, v in MOE_DEFAULTS.items()})
    if getattr(args, "activation", None) is not None:
        c["activation"] = args.activation

    if c["mtp_block_num"] >= c["context_length"]:
        raise ValueError(
            "MTP depth must be smaller than context length"
        )

    out = (
        args.output
        / f"{variant}_seed{args.seed}"
    )

    out.mkdir(parents=True, exist_ok=False)

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    model = GPT(
        **{k: c[k] for k in MODEL_KEYS},
        **moe_model_kwargs(c),
    ).to(device)

    parameters = model.parameters()
    if getattr(args, "rope_no_decay", False):
        # Learned frequencies should not shrink merely due to weight decay.
        parameters = [
            {"params": [p for n, p in model.named_parameters()
                        if not n.endswith(("rope.inv_freq", "rope.log_scale"))]},
            {"params": [p for n, p in model.named_parameters()
                        if n.endswith(("rope.inv_freq", "rope.log_scale"))], "weight_decay": 0.0},
        ]
        c["rope_frequency_weight_decay"] = 0.0
    c["training_recipe"] = dict(schedule=getattr(args, "schedule", "constant"),
        warmup_steps=getattr(args, "warmup_steps", 0),
        betas=getattr(args, "betas", (0.9, 0.999)),
        grad_clip=getattr(args, "grad_clip", None),frequency_grad_clip=getattr(args, "frequency_grad_clip", None))
    optimizer = torch.optim.AdamW(
        parameters,
        betas=getattr(args, "betas", (0.9, 0.999)),
        lr=c["learning_rate"],
        weight_decay=c["weight_decay"],
    )

    train_rng = torch.Generator().manual_seed(
        args.seed + 1
    )

    manifest = dict(
        config=c,
        variant=variant,
        device=str(device),
        torch=torch.__version__,
        python=platform.python_version(),
        data_sha256=hashes,
        source_sha256={
            f: digest(ROOT / f)
            for f in ["model.py", "experiments.py"]
        },
        parameters=sum(
            p.numel() for p in model.parameters()
        ),
        validation_seed=args.seed + 2,
        status="running",
        note=(
            "Fresh start; main-head validation loss. "
            "Training total loss includes MTP when enabled. "
            "Fixed validation RNG windows. "
            "Cross-device bitwise equality is not promised. "
            "MPS uses warn-only determinism; exact repeatability is not guaranteed."
        ),
    )

    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2)
    )

    synchronize(device)
    start = time.perf_counter()
    best_saved_validation = float("inf")

    with (out / "loss.csv").open(
        "x", newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "step",
            "train_total_loss",
            "train_main_loss",
            "train_mtp_loss",
            "train_mtp_depth_losses",
            "val_main_loss",
            "elapsed_seconds",
            "train_moe_aux_loss",
        ])

        for step in range(1, args.steps + 1):
            model.train()
            if getattr(args, "schedule", "constant") == "cosine":
                import math
                warmup = args.warmup_steps
                scale = (step / warmup if step <= warmup else
                         0.5 * (1 + math.cos(math.pi * (step-warmup) / (args.steps-warmup))))
                for group in optimizer.param_groups:
                    group["lr"] = c["learning_rate"] * scale

            x, y = batch(
                data[0], c, train_rng, device
            )

            optimizer.zero_grad(set_to_none=True)

            value, parts = loss(
                model,
                x,
                y,
                use_mtp=True,
                return_parts=True,
            )

            if not torch.isfinite(value):
                raise RuntimeError(f"Non-finite loss at step {step}")
            value.backward()
            frequency = [p for n,p in model.named_parameters() if n.endswith(("rope.inv_freq", "rope.log_scale"))]
            ordinary = [p for n,p in model.named_parameters() if not n.endswith(("rope.inv_freq", "rope.log_scale"))]
            if getattr(args, "grad_clip", None) is not None:
                torch.nn.utils.clip_grad_norm_(ordinary, args.grad_clip, error_if_nonfinite=True)
            if getattr(args, "frequency_grad_clip", None) is not None:
                torch.nn.utils.clip_grad_norm_(frequency, args.frequency_grad_clip, error_if_nonfinite=True)
            optimizer.step()

            should_eval = (
                step == 1
                or step % args.eval_interval == 0
                or step == args.steps
            )

            if not should_eval:
                continue

            model.eval()

            # Reinitialize the validation RNG each time
            # to evaluate on the same token windows.
            val_rng = torch.Generator().manual_seed(
                args.seed + 2
            )

            with torch.no_grad():
                val_values = [
                    loss(
                        model,
                        *batch(
                            data[1],
                            c,
                            val_rng,
                            device,
                        ),
                        use_mtp=False,
                    ).item()
                    for _ in range(args.eval_batches)
                ]

                validation = (
                    sum(val_values) / len(val_values)
                )

            synchronize(device)

            depth_values = [
                p.item()
                for p in parts["depth_losses"]
            ]

            row = [
                step,
                value.item(),
                parts["main_loss"].item(),
                parts["mtp_loss"].item(),
                json.dumps(depth_values),
                validation,
                time.perf_counter() - start,
                parts["moe_aux_loss"].item(),
            ]

            writer.writerow(row)
            f.flush()

            print(
                variant,
                "step:", step,
                "train_main:", row[2],
                "train_mtp:", row[3],
                "val_main:", row[5],
                flush=True,
            )

            torch.save(
                dict(
                    model=model.state_dict(),
                    optimizer=optimizer.state_dict(),
                    config=c,
                    step=step,
                    torch_rng_state=torch.get_rng_state(),
                    train_rng_state=train_rng.get_state(),
                ),
                out / "checkpoint.pt",
            )

            if getattr(args, "keep_best", False) and validation < best_saved_validation:
                import shutil
                best_saved_validation = validation
                shutil.copy2(out / "checkpoint.pt", out / "checkpoint_best.pt")
            if getattr(args, "record_diagnostics", False):
                frequencies = {}
                for name, module in model.named_modules():
                    if hasattr(module, "inv_freq"):
                        values = module.inv_freq.detach()
                        if hasattr(module, "log_scale"):
                            values = values * module.log_scale.detach().exp()
                        frequencies[name] = values.cpu().tolist()
                with (out / "diagnostics.jsonl").open("a") as diagnostics:
                    diagnostics.write(json.dumps(dict(step=step,
                        learning_rates=[g["lr"] for g in optimizer.param_groups],
                        frequency_grad_norm_after_clipping=sum(
                            p.grad.detach().float().square().sum().item()
                            for p in frequency if p.grad is not None) ** 0.5,
                        effective_frequencies=frequencies)) + "\n")

            if step in getattr(args, "checkpoint_steps", ()):
                import shutil
                shutil.copy2(out / "checkpoint.pt", out / f"checkpoint_step{step}.pt")

    manifest["status"] = "completed"
    manifest["checkpoint_sha256"] = digest(
        out / "checkpoint.pt"
    )

    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2)
    )


def main():
    ap = argparse.ArgumentParser(
        description=__doc__
    )

    ap.add_argument(
        "--variant",
        choices=["all", *VARIANTS],
        default="all",
    )
    ap.add_argument(
        "--data-dir",
        type=Path,
        default=ROOT / "data",
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "controlled",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--eval-interval", type=int, default=250)
    ap.add_argument("--eval-batches", type=int, default=20)

    ap.add_argument(
        "--device",
        choices=["auto", "cpu", "mps", "cuda"],
        default="auto",
    )
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument(
        "--tiny",
        action="store_true",
        help="Small model for verification only",
    )

    ap.add_argument("--use-moe", action="store_true")
    ap.add_argument("--num-selectable-experts", type=int, default=9)
    ap.add_argument("--num-shared-experts", type=int, default=1)
    ap.add_argument("--top-k", type=int, default=2)
    ap.add_argument("--moe-aux-weight", type=float, default=0.01)
    ap.add_argument("--activation", choices=["relu", "gelu", "silu", "swiglu"])
    args = ap.parse_args()
    if args.use_moe:
        if args.num_selectable_experts < 1 or args.num_shared_experts < 0:
            ap.error("expert counts must be positive routed / nonnegative shared")
        if not 1 <= args.top_k <= args.num_selectable_experts:
            ap.error("top-k must be between 1 and num-selectable-experts")
        if not 0 <= args.moe_aux_weight < float("inf"):
            ap.error("moe-aux-weight must be finite and nonnegative")

    if min(
        args.steps,
        args.eval_interval,
        args.eval_batches,
        args.threads,
    ) < 1:
        ap.error("numeric settings must be positive")

    torch.set_num_threads(args.threads)

    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    # MPS embedding backward uses index_put accumulation, which has no
    # deterministic implementation. Keep strict checks on other devices.
    torch.use_deterministic_algorithms(
        True, warn_only=(device.type == "mps")
    )

    paths = [
        args.data_dir / "train_tokens.pt",
        args.data_dir / "validation_tokens.pt",
    ]

    data = [
        torch.load(
            p,
            map_location="cpu",
            weights_only=True,
        )
        for p in paths
    ]

    for ids in data:
        if (
            ids.ndim != 1
            or ids.dtype != torch.long
            or len(ids) <= BASE["context_length"]
            or ids.min() < 0
            or ids.max() >= BASE["vocab_size"]
        ):
            raise ValueError(
                "Invalid token tensor: expected 1D "
                "long IDs in [0, 513), length > 128"
            )

    hashes = {
        p.name: digest(p)
        for p in paths
    }

    variants = (
        VARIANTS
        if args.variant == "all"
        else [args.variant]
    )

    for variant in variants:
        run(
            args,
            variant,
            data,
            hashes,
            device,
        )


if __name__ == "__main__":
    main()
