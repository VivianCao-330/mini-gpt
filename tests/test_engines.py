"""Contracts for shared execution, independent of any experiment recipe."""
import copy
import unittest
from unittest.mock import patch

import torch

from engines.training import (
    clip_gradients,
    evaluate_batches,
    get_lr,
    optimizer_step,
    training_steps,
)
from inference.generate import generate, generate_cached


class TrainingEngineTests(unittest.TestCase):
    def test_optimizer_step_keeps_unequal_microbatch_token_weights(self):
        torch.manual_seed(27)
        reference = torch.nn.Linear(3, 2)
        actual = copy.deepcopy(reference)
        x = torch.randn(5, 3)
        targets = torch.tensor([0, 1, 0, 1, -100])
        expected_optimizer = torch.optim.SGD(reference.parameters(), lr=.1)
        optimizer = torch.optim.SGD(actual.parameters(), lr=.1)
        expected_optimizer.zero_grad()
        torch.nn.functional.cross_entropy(reference(x), targets).backward()
        expected_optimizer.step()

        def losses():
            for first, end in ((0, 3), (3, 5)):
                yield torch.nn.functional.cross_entropy(actual(x[first:end]), targets[first:end],
                                                        reduction='sum') / 4

        optimizer_step(optimizer, losses())
        for p, q in zip(reference.parameters(), actual.parameters()):
            torch.testing.assert_close(p, q)

    def test_optimizer_groups_schedule_and_clipping_match_direct_updates(self):
        torch.manual_seed(7)
        reference = torch.nn.Linear(3, 2)
        wrapped = copy.deepcopy(reference)
        x = torch.tensor([[1., 2., 3.]])
        target = torch.tensor([[2., -1.]])

        def optimizer(model):
            return torch.optim.AdamW([
                {'params': [model.weight], 'lr': .03, 'weight_decay': .1},
                {'params': [model.bias], 'lr': .01, 'weight_decay': 0.},
            ])

        def loss(model, inputs, labels):
            value = (model(inputs) - labels).square().mean()
            return value, {'prediction': model(inputs).detach()}

        expected = optimizer(reference)
        actual = optimizer(wrapped)
        losses = []
        for step in range(1, 4):
            reference.train()
            expected.param_groups[0]['lr'] = .03 / step
            expected.zero_grad(set_to_none=True)
            value, _ = loss(reference, x, target)
            value.backward()
            torch.nn.utils.clip_grad_norm_(reference.parameters(), .1)
            expected.step()
            losses.append(value.item())

        def schedule(step):
            actual.param_groups[0]['lr'] = .03 / step

        updates = training_steps(
            wrapped, actual, 3, lambda: (x, target), loss,
            nonfinite_error=lambda step: RuntimeError(str(step)),
            before_step=schedule,
            after_backward=lambda: torch.nn.utils.clip_grad_norm_(wrapped.parameters(), .1),
        )
        seen = []
        for step, (value, diagnostics) in updates:
            self.assertTrue(wrapped.training)
            self.assertEqual(tuple(diagnostics['prediction'].shape), (1, 2))
            seen.append(value.item())
            # Evaluation between updates must not leave the next update in eval mode.
            wrapped.eval()
        self.assertEqual(seen, losses)
        for a, b in zip(reference.parameters(), wrapped.parameters()):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        for key, state in expected.state_dict()['state'].items():
            for field, value in state.items():
                torch.testing.assert_close(value, actual.state_dict()['state'][key][field], rtol=0, atol=0)
        self.assertEqual(actual.param_groups[1]['lr'], .01)

    def test_nonfinite_loss_keeps_caller_error_and_prevents_update(self):
        model = torch.nn.Linear(1, 1)
        original = copy.deepcopy(model.state_dict())
        optimizer = torch.optim.SGD(model.parameters(), lr=.1)
        with self.assertRaisesRegex(ValueError, 'condition at 1'):
            list(training_steps(
                model, optimizer, 2, lambda: (torch.ones(1, 1),),
                lambda m, x: m(x).sum() * float('nan'),
                nonfinite_error=lambda step: ValueError(f'condition at {step}'),
            ))
        for key, value in original.items():
            torch.testing.assert_close(value, model.state_dict()[key], rtol=0, atol=0)
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_evaluation_uses_eval_and_no_grad_without_mutating_weights(self):
        model = torch.nn.Linear(1, 1)
        original = copy.deepcopy(model.state_dict())
        values = iter((2., 4., 9.))

        def objective(m, value):
            self.assertFalse(m.training)
            self.assertFalse(torch.is_grad_enabled())
            return torch.tensor(value)

        result = evaluate_batches(model, lambda: (next(values),), objective, 3)
        self.assertEqual(result, 5.)
        self.assertFalse(model.training)
        for key, value in original.items():
            torch.testing.assert_close(value, model.state_dict()[key], rtol=0, atol=0)

    def test_optimizer_step_rejects_empty_losses(self):
        model = torch.nn.Linear(2, 2)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        with self.assertRaisesRegex(ValueError, "at least one loss"):
            optimizer_step(optimizer, [])

    def test_get_lr_handles_zero_warmup_and_clamped_tail(self):
        self.assertAlmostEqual(get_lr(0, 0, 0.01, 10, min_lr=0.001), 0.01)
        self.assertAlmostEqual(get_lr(10, 0, 0.01, 10, min_lr=0.001), 0.001)
        self.assertAlmostEqual(get_lr(25, 2, 0.01, 10, min_lr=0.001), 0.001)
        self.assertAlmostEqual(get_lr(5, 5, 0.01, 5, min_lr=0.001), 0.01)
        self.assertAlmostEqual(get_lr(6, 5, 0.01, 5, min_lr=0.001), 0.001)

    def test_clip_gradients_scales_and_rejects_nonfinite(self):
        p = torch.nn.Parameter(torch.ones(2))
        p.grad = torch.tensor([3.0, 4.0])
        clip_gradients([p], max_norm=2.5)
        self.assertAlmostEqual(p.grad.norm().item(), 2.5, places=5)
        with self.assertRaisesRegex(ValueError, "positive"):
            clip_gradients([p], max_norm=0)
        p.grad = torch.tensor([float("nan"), 1.0])
        with self.assertRaises(RuntimeError):
            clip_gradients([p], max_norm=1.0)


class InferenceEngineTests(unittest.TestCase):
    def test_temperature_for_both_generation_paths(self):
        class Model(torch.nn.Module):
            def forward(self, ids, past_key_values=None, use_cache=False):
                logits = torch.tensor([0., 2., 4.]).expand(*ids.shape, 3)
                return (logits, True) if use_cache else logits

        prompt = torch.tensor([[0]])
        for cached in (False, True):
            decode = generate
            kwargs = {'context_window': 8, 'use_cache': cached}
            with self.subTest(cached=cached, temperature=0):
                rng = torch.get_rng_state().clone()
                result = decode(Model(), prompt, 5, eos_id=2, temperature=0, **kwargs)
                self.assertEqual(result.tolist(), [[0, 2]])
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            for temperature in (0.5, 1., 2.):
                with self.subTest(cached=cached, temperature=temperature):
                    with patch('inference.generate.torch.multinomial',
                               return_value=torch.tensor([[2]])) as sample:
                        result = decode(Model(), prompt, 5, eos_id=2,
                                        temperature=temperature, **kwargs)
                    self.assertEqual(result.tolist(), [[0, 2]])
                    sample.assert_called_once()
                    # Known logits [0, 2, 4] give adjacent probability ratios exp(2/T).
                    probabilities = sample.call_args.args[0]
                    self.assertAlmostEqual(probabilities.sum().item(), 1., places=6)
                    expected_ratio = torch.exp(torch.tensor(2. / temperature))
                    torch.testing.assert_close(
                        probabilities[0, 1:] / probabilities[0, :-1],
                        expected_ratio.expand(2),
                    )

    def test_invalid_temperature_rejected_before_decoding(self):
        for temperature in (-1., float('nan'), float('inf'), -float('inf')):
            for decode, kwargs in ((generate, {'context_window': 8}), (generate_cached, {})):
                with self.subTest(temperature=temperature, decode=decode.__name__):
                    with self.assertRaisesRegex(ValueError, 'temperature'):
                        decode(None, torch.tensor([[0]]), 0, temperature=temperature, **kwargs)

    def test_cached_prefill_decode_eos_and_zero_token_budget(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.calls = []

            def forward(self, ids, past_key_values=None, use_cache=False):
                self.assertions(ids, past_key_values, use_cache)
                self.calls.append(ids.clone())
                logits = torch.zeros(*ids.shape, 4)
                logits[..., 2 if len(self.calls) < 3 else 3] = 10
                return logits, len(self.calls)

            def assertions(self, ids, cache, enabled):
                assert enabled and not self.training
                assert torch.is_inference_mode_enabled()
                assert cache == (len(self.calls) or None)

        prompt = torch.tensor([[0, 1]])
        for budget, eos, expected, calls in (
            (0, None, [[0, 1]], []),
            (1, None, [[0, 1, 2]], [2]),
            (8, 3, [[0, 1, 2, 2, 3]], [2, 1, 1]),
        ):
            with self.subTest(budget=budget):
                model = Model()
                result = generate(model, prompt, budget, eos_id=eos,
                                  temperature=0, use_cache=True)
                self.assertEqual(result.tolist(), expected)
                self.assertEqual([x.shape[1] for x in model.calls], calls)
                self.assertEqual(prompt.tolist(), [[0, 1]])

    def test_cache_changes_execution_but_preserves_logits_and_seeded_generation(self):
        from models.gpt import GPT

        prompt = torch.tensor([[0, 1, 2]])
        for sliding_window in (None, 1, 3):
            torch.manual_seed(7)
            model = GPT(vocab_size=11, d_model=16, n_heads=4, n_kv_heads=2,
                        d_ff=24, n_layers=2, sliding_window=sliding_window)
            # Compare full-history recomputation with incremental caching.
            # Input cropping is a separate legacy uncached policy.
            for context_window in (None, 16):
                for temperature in (0., 1., 0.7):
                    with self.subTest(sliding_window=sliding_window,
                                      context_window=context_window, temperature=temperature):
                        outputs, scores = [], []
                        for use_cache in (False, True):
                            recorded = []
                            def capture(module, args, result):
                                logits = result[0] if isinstance(result, tuple) else result
                                recorded.append(logits[:, -1, :].clone())
                            handle = model.register_forward_hook(capture)
                            try:
                                torch.manual_seed(19)
                                outputs.append(generate(model, prompt, 6, context_window,
                                                        temperature=temperature, use_cache=use_cache))
                            finally:
                                handle.remove()
                            scores.append(torch.stack(recorded))
                        self.assertTrue(torch.equal(*outputs))
                        torch.testing.assert_close(*scores, atol=1e-6, rtol=1e-5)

    def test_cached_window_eviction_never_rebuilds_or_crops_prompt(self):
        from models.gpt import GPT

        torch.manual_seed(7)
        model = GPT(vocab_size=11, d_model=16, n_heads=4, n_kv_heads=2,
                    d_ff=24, n_layers=2, sliding_window=3)
        prompt = torch.tensor([[0, 1, 2, 3, 4]])
        reference = generate(model, prompt, 6, temperature=0)
        for decode, kwargs in ((generate, {'use_cache': True, 'context_window': 2}),
                               (generate_cached, {})):
            calls = []
            def capture(module, args, result):
                _, cache = result
                calls.append(args[0].shape[1])
                for layer in cache:
                    self.assertEqual(layer['k'].shape[2], 2)
                    self.assertEqual(layer['v'].shape[2], 2)
                    self.assertEqual(layer['next_position'], 4 + len(calls))
                    self.assertEqual(layer['start_position'], layer['next_position'] - 2)
            handle = model.register_forward_hook(capture)
            try:
                # Even a legacy context_window smaller than the prompt must not
                # crop/rebuild cached decoding; the model owns its window.
                actual = decode(model, prompt, 6, temperature=0, **kwargs)
            finally:
                handle.remove()
            self.assertEqual(calls, [5, 1, 1, 1, 1, 1])
            self.assertTrue(torch.equal(reference, actual))

    def test_original_execution_modes_are_preserved(self):
        class Model(torch.nn.Module):
            def forward(self, ids, past_key_values=None, use_cache=False):
                self.execution_mode = (torch.is_grad_enabled(), torch.is_inference_mode_enabled())
                logits = torch.zeros(*ids.shape, 3)
                return (logits, True) if use_cache else logits

        for use_cache in (False, True):
            model = Model()
            result = generate(model, torch.tensor([[0]]), 1, 8,
                              temperature=0, use_cache=use_cache)
            self.assertEqual(model.execution_mode, (False, use_cache))
            self.assertEqual(torch.is_inference(result), use_cache)

    def test_default_temperature_is_one_including_compatibility_wrapper(self):
        class Model(torch.nn.Module):
            def forward(self, ids, past_key_values=None, use_cache=False):
                logits = torch.tensor([0., 1., 2.]).expand(*ids.shape, 3)
                return (logits, True) if use_cache else logits

        prompt = torch.tensor([[0]])
        expected = torch.tensor([[0.09003057, 0.24472848, 0.66524094]])
        for decode, kwargs in ((generate, {}), (generate, {'use_cache': True}),
                               (generate_cached, {})):
            with self.subTest(decode=decode.__name__, kwargs=kwargs):
                with patch('inference.generate.torch.multinomial',
                           return_value=torch.tensor([[2]])) as sample:
                    decode(Model(), prompt, 1, **kwargs)
                torch.testing.assert_close(sample.call_args.args[0], expected)


if __name__ == '__main__':
    unittest.main()
