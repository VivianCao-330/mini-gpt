"""Checks for GRPO advantages, clipped policy loss, and GRPOTrainer rollouts."""

import copy
import math
import unittest
from unittest.mock import patch

import torch

from models.gpt import GPT
from posttraining.algorithms import group_advantages, grpo_policy_loss, kl_k3
from posttraining.posttrainer import GRPOTrainer


def _tiny_policy():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2026)
        return GPT(vocab_size=16, d_model=16, n_heads=2, d_ff=32, n_layers=1)


class GRPOTests(unittest.TestCase):
    def test_group_advantages_normalizes_per_prompt_and_zeros_equal_rewards(self):
        rewards = torch.tensor([[1.0, 3.0], [5.0, 5.0]], requires_grad=True)
        advantages = group_advantages(rewards, eps=1e-8)
        self.assertFalse(advantages.requires_grad)
        expected = torch.tensor([[-1.0 / (1.0 + 1e-8), 1.0 / (1.0 + 1e-8)], [0.0, 0.0]])
        torch.testing.assert_close(advantages, expected, rtol=1e-6, atol=1e-7)

    def test_grpo_policy_loss_zeros_gradient_past_clip_threshold_in_clipped_direction(self):
        # Row 0 (A > 0): token 0 has ratio=1.5 (> 1+0.2, clipped), token 1 has ratio=0.5 (< 1-0.2, unclipped)
        # Row 1 (A < 0): token 0 has ratio=0.5 (< 1-0.2, clipped), token 1 has ratio=1.5 (> 1+0.2, unclipped)
        old_logp = torch.zeros(2, 2, dtype=torch.float64)
        logp = torch.tensor(
            [[math.log(1.5), math.log(0.5)], [math.log(0.5), math.log(1.5)]],
            dtype=torch.float64,
            requires_grad=True,
        )
        advantages = torch.tensor([2.0, -2.0], dtype=torch.float64)
        mask = torch.ones(2, 2, dtype=torch.bool)

        loss = grpo_policy_loss(logp, old_logp, advantages, mask, clip_eps=0.2)
        loss.backward()

        # Clipped directions have exact zero gradient.
        self.assertEqual(logp.grad[0, 0].item(), 0.0)
        self.assertEqual(logp.grad[1, 0].item(), 0.0)
        # Unclipped opposite directions keep exact policy gradient: (-ratio * A) / (num_rows * valid_len).
        self.assertAlmostEqual(logp.grad[0, 1].item(), -(0.5 * 2.0) / 4.0, places=7)
        self.assertAlmostEqual(logp.grad[1, 1].item(), -(1.5 * -2.0) / 4.0, places=7)

    def test_grpo_policy_loss_averages_by_each_completion_length_then_across_completions(self):
        old_logp = torch.zeros(2, 3, dtype=torch.float64)
        logp = torch.tensor(
            [[math.log(1.1), 10.0, -10.0], [math.log(0.9), math.log(1.0), math.log(1.1)]],
            dtype=torch.float64,
            requires_grad=True,
        )
        advantages = torch.tensor([1.0, -1.0], dtype=torch.float64)
        mask = torch.tensor([[True, False, False], [True, True, True]])

        loss = grpo_policy_loss(logp, old_logp, advantages, mask, clip_eps=0.2)
        row0 = -(1.1 * 1.0) / 1.0
        row1 = -((0.9 + 1.0 + 1.1) * -1.0) / 3.0
        self.assertAlmostEqual(loss.item(), (row0 + row1) / 2.0, places=7)

        loss.backward()
        self.assertEqual(logp.grad[0, 1].item(), 0.0)
        self.assertEqual(logp.grad[0, 2].item(), 0.0)

    def test_grpo_trainer_rejects_nonpositive_group_size_or_max_new_tokens(self):
        policy = _tiny_policy()
        optimizer = torch.optim.SGD(policy.parameters(), lr=0.01)
        with self.assertRaises(ValueError):
            GRPOTrainer(policy, optimizer, [[1, 2]], lambda p, c: 1.0, eos=0, group_size=0)
        with self.assertRaises(ValueError):
            GRPOTrainer(policy, optimizer, [[1, 2]], lambda p, c: 1.0, eos=0, max_new_tokens=0)

    def test_grpo_trainer_preserves_eos_truncation_mask_train_mode_and_updates_policy(self):
        eos = 0
        prompts = [[1, 2], [5]]
        # Prompt [1, 2] gets one EOS-terminated completion and one truncated completion (no EOS).
        # Prompt [5] gets two different-length completions so padding and grouping are both exercised.
        scripted = {
            (1, 2): [[3, 0], [4, 6, 7]],
            (5,): [[8, 9, 0], [10]],
        }
        cursors = {key: 0 for key in scripted}

        def fake_generate(model, prompt_ids, max_new_tokens, eos_id=None, temperature=1.0, use_cache=False):
            self.assertFalse(model.training)
            self.assertEqual(eos_id, eos)
            self.assertEqual(temperature, 1.0)
            key = tuple(prompt_ids[0].tolist())
            completion = scripted[key][cursors[key]]
            cursors[key] += 1
            return torch.tensor([[*key, *completion]], dtype=torch.long, device=prompt_ids.device)

        policy = _tiny_policy()
        policy_before = copy.deepcopy(policy).eval()
        optimizer = torch.optim.SGD(policy.parameters(), lr=0.05)

        def reward_fn(prompt, completion):
            # Different rewards within each prompt group, including EOS vs truncated completions.
            return float(len(completion)) + (2.0 if completion[-1] == eos else 0.0)

        trainer = GRPOTrainer(
            policy,
            optimizer,
            prompts,
            reward_fn,
            eos=eos,
            group_size=2,
            max_new_tokens=3,
            batch_size=2,
            clip_eps=0.2,
        )

        forward_calls = []

        def record_forward(model, args):
            forward_calls.append((model.training, torch.is_grad_enabled(), args[0].clone()))

        with (
            patch("posttraining.posttrainer.generate", side_effect=fake_generate),
            policy.register_forward_pre_hook(record_forward),
        ):
            steps = list(trainer.fit())

        self.assertEqual([step for step, _ in steps], [1])
        self.assertTrue(torch.isfinite(steps[0][1]))
        # Call 0: old_logp scoring during rollout (eval, no_grad). Call 1: policy loss (train, grad).
        self.assertEqual(len(forward_calls), 2)
        self.assertEqual(forward_calls[0][:2], (False, False))
        self.assertEqual(forward_calls[1][:2], (True, True))
        torch.testing.assert_close(forward_calls[0][2], forward_calls[1][2])

        # Verify truncated completion [4, 6, 7] did NOT get a fabricated EOS appended (max seq len is 5 -> inputs len 4).
        self.assertEqual(forward_calls[1][2].shape, (4, 4))

        # At the first update on a fresh rollout, ratio == 1 everywhere, so loss == -mean(advantages) == 0.
        self.assertAlmostEqual(steps[0][1].item(), 0.0, places=6)
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(policy.parameters(), policy_before.parameters())))

    def test_grpo_trainer_real_generate_cpu_smoke(self):
        torch.manual_seed(7)
        policy = _tiny_policy()
        before = copy.deepcopy(policy.state_dict())
        optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-2)
        prompts = [[1, 2], [3, 4]]

        # Vary reward by completion content/length so advantages are usually non-zero.
        def toy_reward(prompt, completion):
            return float(sum(completion) % 5) + 0.1 * len(completion)

        trainer = GRPOTrainer(
            policy,
            optimizer,
            prompts,
            toy_reward,
            eos=0,
            group_size=3,
            max_new_tokens=4,
            batch_size=2,
        )
        steps = list(trainer.fit())
        self.assertEqual([step for step, _ in steps], [1])
        self.assertTrue(torch.isfinite(steps[0][1]))
        self.assertTrue(any(not torch.equal(policy.state_dict()[k], before[k]) for k in before))

    def test_kl_k3_preserves_near_zero_precision_gradients_and_large_z_safety(self):
        # FP32 near zero: direct expm1(1e-8) - 1e-8 cancels to 0, polynomial keeps ~5e-17.
        z_tiny = torch.tensor([0.0, 1e-8, -1e-8], dtype=torch.float32, requires_grad=True)
        vals = kl_k3(z_tiny)
        self.assertEqual(vals[0].item(), 0.0)
        self.assertAlmostEqual(vals[1].item(), 5e-17, delta=1e-18)
        self.assertAlmostEqual(vals[2].item(), 5e-17, delta=1e-18)
        vals.sum().backward()
        torch.testing.assert_close(z_tiny.grad, torch.tensor([0.0, 1e-8, -1e-8], dtype=torch.float32))

        # Check accuracy across the 1e-2 switch boundary and large finite z in float64.
        z_wide = torch.tensor([-5.0, -0.02, -0.005, 0.005, 0.02, 10.0], dtype=torch.float64, requires_grad=True)
        out = kl_k3(z_wide)
        expected = torch.expm1(z_wide.detach()) - z_wide.detach()
        torch.testing.assert_close(out, expected, rtol=1e-9, atol=1e-12)
        self.assertTrue((out >= 0).all())
        out.sum().backward()
        torch.testing.assert_close(z_wide.grad, torch.expm1(z_wide.detach()), rtol=1e-9, atol=1e-12)
        self.assertTrue(torch.isfinite(z_wide.grad).all())

    def test_grpo_policy_loss_with_optional_kl_matches_formula_and_masks_padding(self):
        old_logp = torch.zeros(2, 2, dtype=torch.float64)
        logp = torch.tensor([[-1.0, -5.0], [-2.0, -1.0]], dtype=torch.float64, requires_grad=True)
        ref_logp = torch.tensor([[-0.5, 10.0], [-2.0, -1.5]], dtype=torch.float64)
        advantages = torch.tensor([0.0, 0.0], dtype=torch.float64)
        mask = torch.tensor([[True, False], [True, True]])

        with self.assertRaises(ValueError):
            grpo_policy_loss(logp, old_logp, advantages, mask, kl_coef=-0.1)
        with self.assertRaises(ValueError):
            grpo_policy_loss(logp, old_logp, advantages, mask, kl_coef=0.1)

        loss = grpo_policy_loss(logp, old_logp, advantages, mask, ref_logp=ref_logp, kl_coef=0.2)
        # With advantages == 0, only the KL term remains:
        # Row 0 valid token 0: z = 0.5 -> k3 = exp(0.5) - 1.5
        # Row 1 valid tokens: z = 0.0 (-> 0), z = -0.5 -> k3 = exp(-0.5) - 0.5
        row0 = 0.2 * (math.exp(0.5) - 1.5) / 1.0
        row1 = 0.2 * (0.0 + (math.exp(-0.5) - 0.5)) / 2.0
        self.assertAlmostEqual(loss.item(), (row0 + row1) / 2.0, places=7)

        loss.backward()
        # Masked padding position gets exact 0 gradient even though ref_logp - logp = 15.0 there.
        self.assertEqual(logp.grad[0, 1].item(), 0.0)
        # When logp < ref_logp (z > 0), d(kl)/d(logp) = -(exp(z) - 1) < 0, pulling logp up toward ref_logp.
        self.assertLess(logp.grad[0, 0].item(), 0.0)
        # When logp > ref_logp (z < 0), d(kl)/d(logp) > 0, pulling logp down toward ref_logp.
        self.assertGreater(logp.grad[1, 1].item(), 0.0)

    def test_grpo_trainer_reference_kl_validation_freeze_and_toggle(self):
        policy = _tiny_policy()
        optimizer = torch.optim.SGD(policy.parameters(), lr=0.02)

        with self.assertRaises(ValueError):
            GRPOTrainer(policy, optimizer, [[1, 2]], lambda p, c: 1.0, eos=0, kl_coef=0.1)
        with self.assertRaises(ValueError):
            GRPOTrainer(policy, optimizer, [[1, 2]], lambda p, c: 1.0, eos=0, ref_model=policy, kl_coef=0.1)
        with self.assertRaises(ValueError):
            GRPOTrainer(
                policy, optimizer, [[1, 2]], lambda p, c: 1.0,
                eos=0, ref_model=copy.copy(policy), kl_coef=0.1,
            )

        # When kl_coef == 0, ref_model is never called even if provided.
        reference = copy.deepcopy(policy)
        with torch.no_grad():
            reference.lm_head.weight.mul_(0.5)
        ref_calls = []
        with reference.register_forward_pre_hook(lambda model, _args: ref_calls.append(model.training)):
            trainer_no_kl = GRPOTrainer(
                policy, optimizer, [[1, 2]], lambda p, c: float(len(c)),
                eos=0, group_size=2, max_new_tokens=3, batch_size=1, ref_model=reference, kl_coef=0.0,
            )
            list(trainer_no_kl.fit())
        self.assertEqual(ref_calls, [])

        # When kl_coef > 0, ref_model runs in eval + no_grad, stays frozen, and contributes positive KL loss.
        policy_before = copy.deepcopy(policy.state_dict())
        ref_before = copy.deepcopy(reference.state_dict())
        ref_modes = []
        with reference.register_forward_pre_hook(
            lambda model, _args: ref_modes.append((model.training, torch.is_grad_enabled()))
        ):
            trainer_kl = GRPOTrainer(
                policy, optimizer, [[1, 2]], lambda p, c: 1.0,
                eos=0, group_size=2, max_new_tokens=3, batch_size=1, ref_model=reference, kl_coef=0.5,
            )
            steps = list(trainer_kl.fit())

        self.assertEqual(ref_modes, [(False, False)])
        # All rewards equal -> advantages == 0, so positive loss comes purely from KL > 0.
        self.assertGreater(steps[0][1].item(), 0.0)
        self.assertTrue(any(not torch.equal(policy.state_dict()[k], policy_before[k]) for k in policy_before))
        for key, value in reference.state_dict().items():
            torch.testing.assert_close(value, ref_before[key], rtol=0, atol=0)
        self.assertTrue(all(param.grad is None for param in reference.parameters()))
        self.assertTrue(all(not param.requires_grad for param in reference.parameters()))

    def test_grpo_trainer_caches_rewards_and_ref_logp_across_update_epochs(self):
        policy = _tiny_policy()
        reference = copy.deepcopy(policy)
        optimizer = torch.optim.SGD(policy.parameters(), lr=0.02)
        reward_calls = 0
        ref_calls = 0

        def counting_reward(prompt, completion):
            nonlocal reward_calls
            reward_calls += 1
            return float(len(completion))

        trainer = GRPOTrainer(
            policy,
            optimizer,
            [[1, 2]],
            counting_reward,
            eos=0,
            group_size=2,
            max_new_tokens=3,
            batch_size=1,
            update_epochs=3,
            ref_model=reference,
            kl_coef=0.2,
        )
        with reference.register_forward_pre_hook(lambda _m, _a: None):
            orig_forward = reference.forward

            def count_ref(*args, **kwargs):
                nonlocal ref_calls
                ref_calls += 1
                return orig_forward(*args, **kwargs)

            with patch.object(reference, "forward", side_effect=count_ref):
                steps = list(trainer.fit())

        self.assertEqual([step for step, _ in steps], [1, 2, 3])
        # One rollout of 2 completions reused across 3 epochs -> 2 reward calls and 1 ref forward.
        self.assertEqual(reward_calls, 2)
        self.assertEqual(ref_calls, 1)


if __name__ == "__main__":
    unittest.main()
