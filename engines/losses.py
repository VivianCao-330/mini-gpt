"""Next-token cross entropy with the existing MTP and MoE objectives."""
import torch
import torch.nn.functional as F


def main_loss_from_logits(logits, targets, *, reduction="mean", fp32=False):
    """Cross-entropy over batch and token-position axes."""

    if fp32 and logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()
    return F.cross_entropy(
        logits.flatten(0, 1),
        targets.flatten(),
        reduction=reduction,
    )


def loss(model, x, y, use_mtp=False, return_parts=False, *, fp32_ce=False):
    """
    When use_mtp=False:
        ordinary main-model next-token loss.

    When use_mtp=True:
        main loss + weighted average MTP auxiliary loss.

    In training mode, enabled MoE adds its weighted load-balancing loss.
    Evaluation excludes this term. return_parts=True returns detached diagnostics.
    fp32_ce computes cross entropy in FP32 when logits use lower precision.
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

        main_loss = main_loss_from_logits(main_logits, y, fp32=fp32_ce)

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

        main_loss = main_loss_from_logits(main_logits, y, fp32=fp32_ce)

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

            depth_loss = main_loss_from_logits(logits, targets, fp32=fp32_ce)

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
