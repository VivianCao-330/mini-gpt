"""Effective-batch update equivalence, reporting, and vectorized sampling."""
import copy
import unittest
from unittest.mock import Mock

import torch

from engines.training import batch, training_steps


class AccumulationTests(unittest.TestCase):
    def test_microbatches_match_large_batch_updates_and_reports(self):
        torch.manual_seed(17)
        large = torch.nn.Linear(3, 2).double()
        small = copy.deepcopy(large)
        reference = torch.optim.AdamW(large.parameters(), lr=.02)
        accumulated = torch.optim.AdamW(small.parameters(), lr=.02)
        inputs = torch.randn(2, 6, 3, dtype=torch.float64)
        targets = torch.randn(2, 6, 2, dtype=torch.float64)
        expected_losses, expected_grads = [], []
        for x, y in zip(inputs, targets):
            reference.zero_grad(set_to_none=True)
            value = (large(x) - y).square().mean()
            value.backward()
            expected_losses.append(value.detach())
            expected_grads.append([p.grad.clone() for p in large.parameters()])
            torch.nn.utils.clip_grad_norm_(large.parameters(), .2)
            reference.step()
        batches = iter((x[i:i+2], y[i:i+2]) for x, y in zip(inputs, targets)
                       for i in range(0, 6, 2))
        actual_grads = []

        def clip():
            actual_grads.append([p.grad.clone() for p in small.parameters()])
            torch.nn.utils.clip_grad_norm_(small.parameters(), .2)

        def objective(model, x, y):
            value = (model(x) - y).square().mean()
            return value, {"main": value, "depths": [value * 2], "empty": []}

        schedule = Mock()
        updates = list(training_steps(
            small, accumulated, 2, lambda: next(batches), objective,
            accumulation_steps=3, before_step=schedule, after_backward=clip,
            nonfinite_error=lambda step: RuntimeError(str(step)),
        ))
        self.assertEqual(schedule.call_count, 2)
        self.assertEqual([item.args[0] for item in schedule.call_args_list], [1, 2])
        for step, (value, report) in updates:
            torch.testing.assert_close(value, expected_losses[step-1])
            torch.testing.assert_close(report["main"], value)
            torch.testing.assert_close(report["depths"][0], value * 2)
            self.assertFalse(value.requires_grad)
            self.assertFalse(report["main"].requires_grad)
        for expected, actual in zip(expected_grads, actual_grads):
            torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
        for left, right in zip(large.parameters(), small.parameters()):
            torch.testing.assert_close(right, left, rtol=1e-12, atol=1e-12)
        for state in accumulated.state.values():
            self.assertEqual(state["step"].item(), 2)

    def test_nonfinite_later_microbatch_aborts_whole_update(self):
        model = torch.nn.Linear(1, 1)
        initial = copy.deepcopy(model.state_dict())
        optimizer = torch.optim.AdamW(model.parameters())
        factors = iter((1., float("nan")))
        with self.assertRaisesRegex(RuntimeError, "bad 1"):
            list(training_steps(
                model, optimizer, 1, lambda: (torch.ones(1, 1),),
                lambda m, x: m(x).sum() * next(factors), accumulation_steps=2,
                nonfinite_error=lambda step: RuntimeError(f"bad {step}"),
            ))
        self.assertFalse(optimizer.state)
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, initial[name], rtol=0, atol=0)

    def test_vectorized_batch_preserves_sampling_targets_and_rng(self):
        ids = torch.arange(41)
        for size, length in ((1, 1), (5, 7), (3, 40)):
            rng = torch.Generator().manual_seed(42)
            reference_rng = torch.Generator().manual_seed(42)
            starts = torch.randint(len(ids)-length, (size,), generator=reference_rng).tolist()
            x, y = batch(ids, dict(batch_size=size, context_length=length), rng, "cpu")
            torch.testing.assert_close(x, torch.stack([ids[i:i+length] for i in starts]))
            torch.testing.assert_close(y, torch.stack([ids[i+1:i+length+1] for i in starts]))
            torch.testing.assert_close(rng.get_state(), reference_rng.get_state())
            self.assertTrue(x.is_contiguous() and y.is_contiguous())

    def test_invalid_accumulation_fails_before_loading_data(self):
        for count in (0, -1, 1.5, True):
            load = Mock()
            with self.assertRaisesRegex(ValueError, "accumulation_steps"):
                list(training_steps(None, None, 1, load, None, accumulation_steps=count,
                                    nonfinite_error=RuntimeError))
            load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
