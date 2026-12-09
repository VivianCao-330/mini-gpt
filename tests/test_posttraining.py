"""Unit tests for posttraining SFT helpers, LoRA state handling, and SFT runner."""
import json
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import torch

from models.gpt import GPT
from posttraining.algorithms import (
    IGNORE_LABEL,
    LoRALinear,
    attach_attention_lora,
    load_lora_state,
    lora_state_dict,
    sft_example,
)
from posttraining.sft import run as run_sft


class _ByteEncoder:
    def encode(self, text):
        return list(text.encode("utf-8"))


class PosttrainingTests(unittest.TestCase):
    def test_sft_example_masks_prompt_and_rejects_empty_prompt(self):
        inputs, targets = sft_example([10, 11], [20, 21], eos=99)
        self.assertEqual(inputs.tolist(), [10, 11, 20, 21])
        self.assertEqual(targets.tolist(), [IGNORE_LABEL, 20, 21, 99])
        with self.assertRaisesRegex(ValueError, "nonempty"):
            sft_example([], [20, 21], eos=99)

    def test_lora_attach_export_and_strict_load_roundtrip(self):
        torch.manual_seed(0)
        base = GPT(vocab_size=32, d_model=16, n_heads=2, d_ff=32, n_layers=2).eval()
        tokens = torch.tensor([[1, 2, 3, 4]])
        expected_before = base(tokens).detach()

        attach_attention_lora(base, rank=4, alpha=8)
        # B initializes to zero so attached LoRA preserves initial base outputs.
        torch.testing.assert_close(base(tokens), expected_before, rtol=0, atol=0)
        trainable = [name for name, p in base.named_parameters() if p.requires_grad]
        self.assertEqual(len(trainable), 8)  # 2 layers * (W_q, W_v) * (A, B)
        for block in base.blocks:
            self.assertIsInstance(block.attention.W_q, LoRALinear)
            self.assertIsInstance(block.attention.W_v, LoRALinear)

        with torch.no_grad():
            for name, p in base.named_parameters():
                if name.endswith(".B"):
                    p.fill_(0.25)
        expected_after = base(tokens).detach()
        exported = lora_state_dict(base)
        self.assertEqual(set(exported), set(trainable))
        # Backward-compatible extraction when state=None.
        compat_exported = load_lora_state(base)
        self.assertEqual(set(compat_exported), set(exported))

        restored = GPT(vocab_size=32, d_model=16, n_heads=2, d_ff=32, n_layers=2).eval()
        restored.load_state_dict(
            {k.replace(".base.", "."): v for k, v in base.state_dict().items() if not k.endswith((".A", ".B"))},
            strict=True,
        )
        attach_attention_lora(restored, rank=4, alpha=8)
        load_lora_state(restored, exported)
        torch.testing.assert_close(restored(tokens), expected_after, rtol=0, atol=0)

        bad_state = dict(exported)
        bad_state["blocks.0.attention.W_q.typo"] = torch.zeros(1)
        with self.assertRaisesRegex(ValueError, "mismatch"):
            load_lora_state(restored, bad_state)

        missing_state = dict(exported)
        missing_state.pop(next(iter(missing_state)))
        with self.assertRaisesRegex(ValueError, "mismatch"):
            load_lora_state(restored, missing_state)

    def test_sft_run_smoke(self):
        torch.manual_seed(1)
        model = GPT(vocab_size=257, d_model=16, n_heads=2, d_ff=32, n_layers=1)
        attach_attention_lora(model, rank=2, alpha=4)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
        rows = [
            {"question": "hi", "answer": "hello"},
            {"question": "2+2", "answer": "4"},
            {"question": "sky", "answer": "blue"},
        ]
        with tempfile.TemporaryDirectory() as directory:
            dataset_path = Path(directory) / "sft.jsonl"
            dataset_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
            steps = list(run_sft(model, optimizer, dataset_path, _ByteEncoder(), eos=256, batch_size=2))
        self.assertEqual(len(steps), 2)
        for index, (step, report) in enumerate(steps, start=1):
            self.assertEqual(step, index)
            self.assertTrue(torch.isfinite(report))

    def test_sft_accumulation_matches_full_batches_with_unequal_answer_lengths(self):
        torch.manual_seed(2)
        full = GPT(vocab_size=257, d_model=16, n_heads=2, d_ff=32, n_layers=1).double()
        split = deepcopy(full)
        full_optimizer = torch.optim.SGD(full.parameters(), lr=0.1)
        split_optimizer = torch.optim.SGD(split.parameters(), lr=0.1)
        rows = [{"question": "Q", "answer": answer} for answer in ("a", "bb", "ccc", "ddddd", "eeeeeeee")]

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sft.jsonl"
            path.write_text("\n".join(json.dumps(row) for row in rows))
            torch.manual_seed(3)
            full_steps = list(run_sft(full, full_optimizer, path, _ByteEncoder(), eos=256, batch_size=3))
            torch.manual_seed(3)
            split_steps = list(run_sft(split, split_optimizer, path, _ByteEncoder(), eos=256,
                                       batch_size=1, accumulation_steps=3))

        self.assertEqual([step for step, _ in split_steps], [1, 2])
        torch.testing.assert_close(full_steps, split_steps)
        torch.testing.assert_close(full.state_dict(), split.state_dict())


if __name__ == "__main__":
    unittest.main()
