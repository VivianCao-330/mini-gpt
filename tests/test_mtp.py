
"""Tests for optional sequential MTP in mini-gpt.

Run from the project root:
    python tests/test_mtp.py
"""

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model import GPT
import experiments


def make_model(depth=0, checkpoint=False):
    return GPT(
        vocab_size=32,
        d_model=32,
        n_heads=4,
        d_ff=64,
        n_layers=2,
        mtp_block_num=depth,
        mtp_weight=0.3,
        use_checkpoint=checkpoint,
    )


def make_tokens():
    return torch.tensor([
        [1, 2, 3, 4, 5, 6],
        [7, 8, 9, 10, 11, 12],
    ], dtype=torch.long)


def make_xy():
    tokens = make_tokens()
    return tokens[:, :-1], tokens[:, 1:]


class TestMTP(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(42)

    def test_01_baseline_no_mtp(self):
        model = make_model(depth=0)
        x, y = make_xy()

        logits = model(x)

        self.assertEqual(
            logits.shape,
            (2, 5, 32),
        )

        self.assertEqual(
            model.mtp_block_num, 0
        )

        self.assertEqual(
            len(model.mtp_blocks), 0
        )

        ordinary_loss = F.cross_entropy(
            logits.flatten(0, 1),
            y.flatten(),
        )

        script_loss = experiments.loss(
            model, x, y, use_mtp=True
        )

        torch.testing.assert_close(
            ordinary_loss, script_loss
        )

    def test_02_mtp_output_shapes(self):
        model = make_model(depth=2)

        tokens = make_tokens()
        x = tokens[:, :-1]

        main_logits, mtp_logits = model(
            x,
            return_mtp=True,
            full_tokens=tokens,
        )

        self.assertEqual(
            main_logits.shape, (2, 5, 32)
        )

        self.assertEqual(len(mtp_logits), 2)

        self.assertEqual(
            mtp_logits[0].shape,
            (2, 4, 32),
        )

        self.assertEqual(
            mtp_logits[1].shape,
            (2, 3, 32),
        )

    def test_03_ground_truth_alignment(self):
        """Inspect actual IDs received by the embedding."""

        model = make_model(depth=2)
        tokens = make_tokens()

        observed = []

        def record_embedding(module, args):
            observed.append(
                args[0].detach().clone()
            )

        hook = model.embedding.register_forward_pre_hook(
            record_embedding
        )

        try:
            model(
                tokens[:, :-1],
                return_mtp=True,
                full_tokens=tokens,
            )
        finally:
            hook.remove()

        # First embedding call: main GPT inputs.
        # Second: ground truth for MTP depth 1.
        # Third: ground truth for MTP depth 2.
        self.assertEqual(len(observed), 3)

        torch.testing.assert_close(
            observed[0], tokens[:, :-1]
        )

        torch.testing.assert_close(
            observed[1], tokens[:, 1:-1]
        )

        torch.testing.assert_close(
            observed[2], tokens[:, 2:-1]
        )

    def test_04_loss_target_alignment(self):
        model = make_model(depth=2)
        tokens = make_tokens()

        x = tokens[:, :-1]
        y = tokens[:, 1:]

        main_logits, mtp_logits = model(
            x,
            return_mtp=True,
            full_tokens=tokens,
        )

        expected_main = F.cross_entropy(
            main_logits.flatten(0, 1),
            y.flatten(),
        )

        expected_mtp = torch.stack([
            F.cross_entropy(
                mtp_logits[0].flatten(0, 1),
                tokens[:, 2:].flatten(),
            ),
            F.cross_entropy(
                mtp_logits[1].flatten(0, 1),
                tokens[:, 3:].flatten(),
            ),
        ]).mean()

        expected_total = (
            expected_main + 0.3 * expected_mtp
        )

        actual_total, parts = experiments.loss(
            model,
            x,
            y,
            use_mtp=True,
            return_parts=True,
        )

        torch.testing.assert_close(
            actual_total, expected_total
        )

        torch.testing.assert_close(
            parts["main_loss"], expected_main
        )

        torch.testing.assert_close(
            parts["mtp_loss"], expected_mtp
        )

    def test_05_main_logits_unchanged(self):
        """Requesting MTP must not change main logits."""

        model = make_model(depth=2)
        model.eval()

        tokens = make_tokens()
        x = tokens[:, :-1]

        with torch.no_grad():
            ordinary_logits = model(x)

            main_logits, mtp_logits = model(
                x,
                return_mtp=True,
                full_tokens=tokens,
            )

        torch.testing.assert_close(
            ordinary_logits, main_logits
        )

        self.assertEqual(len(mtp_logits), 2)

    def test_06_no_future_token_leakage(self):
        """
        Changing the final ground-truth token must not
        alter predictions at earlier MTP positions.
        """

        model = make_model(depth=2)
        model.eval()

        original = make_tokens()
        modified = original.clone()

        # Change only the final token.
        modified[:, -1] = 20

        with torch.no_grad():
            _, logits_a = model(
                original[:, :-1],
                return_mtp=True,
                full_tokens=original,
            )

            _, logits_b = model(
                modified[:, :-1],
                return_mtp=True,
                full_tokens=modified,
            )

        # The MTP inputs exclude the final token.
        # Thus all MTP logits must be unchanged.
        for a, b in zip(logits_a, logits_b):
            torch.testing.assert_close(a, b)

        # Stronger check: change a later token that
        # does enter the MTP computation.
        modified2 = original.clone()
        modified2[:, -2] = 21

        with torch.no_grad():
            _, logits_c = model(
                modified2[:, :-1],
                return_mtp=True,
                full_tokens=modified2,
            )

        # At the earliest position, the modified
        # later token must not influence the result.
        for a, c in zip(logits_a, logits_c):
            torch.testing.assert_close(
                a[:, 0, :],
                c[:, 0, :],
            )

    def test_07_auxiliary_gradients(self):
        model = make_model(depth=2)
        model.train()

        tokens = make_tokens()

        _, mtp_logits = model(
            tokens[:, :-1],
            return_mtp=True,
            full_tokens=tokens,
        )

        # Use ONLY auxiliary losses to establish
        # which parameters they can update.
        auxiliary_loss = torch.stack([
            F.cross_entropy(
                logits.flatten(0, 1),
                tokens[:, i + 2:].flatten(),
            )
            for i, logits in enumerate(mtp_logits)
        ]).mean()

        model.zero_grad(set_to_none=True)
        auxiliary_loss.backward()

        # Shared embedding receives gradients.
        emb_grad = model.embedding.weight.grad

        self.assertIsNotNone(emb_grad)
        self.assertTrue(torch.isfinite(emb_grad).all())
        self.assertGreater(
            emb_grad.abs().sum().item(), 0
        )

        # Main GPT backbone receives gradients.
        main_grad = (
            model.blocks[0].attention.W_q.weight.grad
        )

        self.assertIsNotNone(main_grad)
        self.assertTrue(torch.isfinite(main_grad).all())
        self.assertGreater(
            main_grad.abs().sum().item(), 0
        )

        # Both auxiliary blocks receive gradients.
        for block in model.mtp_blocks:
            grads = [
                p.grad for p in block.parameters()
                if p.requires_grad
            ]

            self.assertTrue(
                all(g is not None for g in grads)
            )

            self.assertTrue(
                all(torch.isfinite(g).all() for g in grads)
            )

            self.assertGreater(
                sum(g.abs().sum().item() for g in grads),
                0,
            )

    def test_08_mtp_weight_zero(self):
        model = make_model(depth=2)
        model.mtp_weight = 0.0

        x, y = make_xy()

        total, parts = experiments.loss(
            model,
            x,
            y,
            use_mtp=True,
            return_parts=True,
        )

        torch.testing.assert_close(
            total,
            parts["main_loss"],
        )

    def test_09_baseline_weights_compatible(self):
        """
        Enabling MTP must not alter the main-model
        parameter shapes or loading interfaces.
        """

        baseline = make_model(depth=0)
        mtp_model = make_model(depth=2)

        result = mtp_model.load_state_dict(
            baseline.state_dict(),
            strict=False,
        )

        self.assertEqual(result.unexpected_keys, [])

        self.assertTrue(
            all(
                key.startswith("mtp_")
                for key in result.missing_keys
            )
        )

        baseline.eval()
        mtp_model.eval()

        x, _ = make_xy()

        with torch.no_grad():
            logits_a = baseline(x)
            logits_b = mtp_model(x)

        torch.testing.assert_close(
            logits_a, logits_b
        )

    def test_10_cached_inference_unchanged(self):
        model = make_model(depth=2)
        model.eval()

        x, _ = make_xy()

        with torch.no_grad():
            full_logits = model(x)

            first, cache = model(
                x[:, :3],
                use_cache=True,
            )

            second, next_cache = model(
                x[:, 3:],
                past_key_values=cache,
                use_cache=True,
            )

        combined = torch.cat(
            [first, second], dim=1
        )

        torch.testing.assert_close(
            combined,
            full_logits,
            atol=1e-5,
            rtol=1e-5,
        )

        self.assertEqual(
            len(next_cache),
            len(model.blocks),
        )

    def test_11_checkpoint_equivalence(self):
        model = make_model(depth=2)
        model.train()

        x, y = make_xy()

        model.use_checkpoint = False
        model.zero_grad(set_to_none=True)

        loss_normal = experiments.loss(
            model, x, y, use_mtp=True
        )

        loss_normal.backward()

        grads_normal = {
            name: p.grad.detach().clone()
            for name, p in model.named_parameters()
            if p.grad is not None
        }

        model.use_checkpoint = True
        model.zero_grad(set_to_none=True)

        loss_checkpoint = experiments.loss(
            model, x, y, use_mtp=True
        )

        loss_checkpoint.backward()

        torch.testing.assert_close(
            loss_normal, loss_checkpoint,
            atol=1e-5,
            rtol=1e-5,
        )

        for name, p in model.named_parameters():
            if name in grads_normal:
                self.assertIsNotNone(
                    p.grad, msg=name
                )

                torch.testing.assert_close(
                    p.grad,
                    grads_normal[name],
                    atol=1e-5,
                    rtol=1e-5,
                    msg=name,
                )

    def test_12_validation_main_only(self):
        model = make_model(depth=2)
        model.eval()

        x, y = make_xy()

        validation = experiments.loss(
            model, x, y, use_mtp=False
        )

        logits = model(x)

        expected = F.cross_entropy(
            logits.flatten(0, 1),
            y.flatten(),
        )

        torch.testing.assert_close(
            validation, expected
        )

    def test_13_invalid_inputs(self):
        model = make_model(depth=2)
        x, _ = make_xy()

        with self.assertRaises(ValueError):
            model(
                x,
                return_mtp=True,
                full_tokens=None,
            )

        with self.assertRaises(ValueError):
            model(
                x,
                return_mtp=True,
                full_tokens=torch.randint(
                    0, 32, (2, 5)
                ),
            )

        with self.assertRaises(ValueError):
            make_model(depth=-1)

    def test_14_full_training_integration(self):
        """
        Run one actual optimizer step, validation,
        logging, manifest creation and checkpoint save.
        """

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)

            args = SimpleNamespace(
                seed=42,
                steps=1,
                eval_interval=1,
                eval_batches=1,
                tiny=True,
                output=output,
            )

            g = torch.Generator().manual_seed(100)

            train_ids = torch.randint(
                0, 513, (300,), generator=g
            )

            val_ids = torch.randint(
                0, 513, (300,), generator=g
            )

            data = [train_ids, val_ids]
            hashes = {"test": "synthetic"}

            experiments.run(
                args,
                "mtp_1",
                data,
                hashes,
                torch.device("cpu"),
            )

            result_dir = output / "mtp_1_seed42"

            self.assertTrue(
                (result_dir / "checkpoint.pt").exists()
            )

            with (result_dir / "loss.csv").open() as f:
                rows = list(csv.DictReader(f))

            self.assertEqual(len(rows), 1)

            self.assertTrue(
                float(rows[0]["train_total_loss"]) > 0
            )

            self.assertTrue(
                float(rows[0]["val_main_loss"]) > 0
            )

            manifest = json.loads(
                (result_dir / "manifest.json").read_text()
            )

            self.assertEqual(
                manifest["status"], "completed"
            )

            self.assertEqual(
                manifest["config"]["mtp_block_num"], 1
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
