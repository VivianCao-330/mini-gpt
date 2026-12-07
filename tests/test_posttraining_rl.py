"""Unit and CPU smoke tests for Dr. GRPO, SAPO, RLOO, OPD, and PPO."""

import copy
import math
import unittest
from unittest.mock import patch

import torch

from models.gpt import GPT
from posttraining.algorithms import (
    PolicyWithValueHead,
    compute_gae,
    dr_grpo_advantages,
    dr_grpo_policy_loss,
    opd_loss,
    ppo_loss,
    rloo_advantages,
    rloo_policy_loss,
    sapo_policy_loss,
)
from posttraining.posttrainer import (
    DrGRPOTrainer,
    OPDTrainer,
    PPOTrainer,
    RLOOTrainer,
    SAPOTrainer,
)


def _tiny_policy(seed=2026, vocab_size=16):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return GPT(vocab_size=vocab_size, d_model=16, n_heads=2, d_ff=32, n_layers=1)


def _toy_reward(_prompt, completion):
    return float(sum(completion) % 5) + 0.25 * len(completion)


class DrGRPOTests(unittest.TestCase):
    def test_dr_grpo_advantages_center_without_std_division(self):
        rewards = torch.tensor([[1.0, 5.0], [3.0, 3.0]], requires_grad=True)
        advantages = dr_grpo_advantages(rewards)
        self.assertFalse(advantages.requires_grad)
        torch.testing.assert_close(advantages, torch.tensor([[-2.0, 2.0], [0.0, 0.0]]))

    def test_dr_grpo_policy_loss_uses_fixed_max_completion_tokens_denominator(self):
        old_logp = torch.zeros(2, 4, dtype=torch.float64)
        logp = torch.tensor(
            [[math.log(1.1), 5.0, -5.0, 3.0], [math.log(0.9), math.log(1.0), math.log(1.1), -2.0]],
            dtype=torch.float64,
            requires_grad=True,
        )
        advantages = torch.tensor([2.0, -2.0], dtype=torch.float64)
        mask = torch.tensor([[True, False, False, False], [True, True, True, False]])

        loss = dr_grpo_policy_loss(
            logp, old_logp, advantages, mask, max_completion_tokens=4, clip_eps=0.2
        )
        # Both length-1 and length-3 completions divide by fixed max_completion_tokens = 4.
        row0 = -(1.1 * 2.0) / 4.0
        row1 = -((0.9 + 1.0 + 1.1) * -2.0) / 4.0
        self.assertAlmostEqual(loss.item(), (row0 + row1) / 2.0, places=7)

        loss.backward()
        self.assertEqual(logp.grad[0, 1].item(), 0.0)
        self.assertEqual(logp.grad[1, 3].item(), 0.0)

    def test_dr_grpo_trainer_cpu_smoke(self):
        torch.manual_seed(11)
        policy = _tiny_policy()
        before = copy.deepcopy(policy.state_dict())
        optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-2)
        trainer = DrGRPOTrainer(
            policy, optimizer, [[1, 2], [3, 4]], _toy_reward,
            eos=0, group_size=3, max_new_tokens=4, batch_size=2,
        )
        steps = list(trainer.fit())
        self.assertEqual([step for step, _ in steps], [1])
        self.assertTrue(torch.isfinite(steps[0][1]))
        self.assertTrue(any(not torch.equal(policy.state_dict()[k], before[k]) for k in before))


class SAPOTests(unittest.TestCase):
    def test_sapo_initial_gradient_at_ratio_one_matches_unclipped_for_both_signs(self):
        old_logp = torch.tensor([[-1.2, -0.7], [-0.4, -2.1]], dtype=torch.float64)
        advantages = torch.tensor([2.5, -1.75], dtype=torch.float64)
        mask = torch.tensor([[True, True], [True, False]])

        logp_sapo = old_logp.clone().requires_grad_(True)
        loss_sapo = sapo_policy_loss(
            logp_sapo, old_logp, advantages, mask, tau_pos=1.0, tau_neg=2.2
        )
        loss_sapo.backward()

        logp_ref = old_logp.clone().requires_grad_(True)
        ratio = (logp_ref - old_logp).masked_fill(~mask, 0.0).exp()
        unclipped = -(ratio * advantages.reshape(-1, 1)).masked_fill(~mask, 0.0)
        loss_ref = (unclipped.sum(dim=-1) / mask.sum(dim=-1)).mean()
        loss_ref.backward()

        torch.testing.assert_close(logp_sapo.grad, logp_ref.grad, rtol=1e-12, atol=1e-12)
        self.assertEqual(logp_sapo.grad[1, 1].item(), 0.0)

    def test_sapo_soft_gate_decays_away_from_one_and_asymmetric_tau(self):
        old_logp = torch.zeros(2, 1, dtype=torch.float64)
        logp = torch.tensor([[math.log(1.5)], [math.log(1.5)]], dtype=torch.float64, requires_grad=True)
        advantages = torch.tensor([1.0, -1.0], dtype=torch.float64)
        mask = torch.ones(2, 1, dtype=torch.bool)

        loss = sapo_policy_loss(logp, old_logp, advantages, mask, tau_pos=1.0, tau_neg=3.0)
        loss.backward()
        # Both decay below unclipped gradient magnitude (0.5 * ratio = 0.75); larger tau_neg decays faster.
        pos_grad_mag = abs(logp.grad[0, 0].item())
        neg_grad_mag = abs(logp.grad[1, 0].item())
        self.assertLess(pos_grad_mag, 0.75)
        self.assertLess(neg_grad_mag, pos_grad_mag)

        with self.assertRaises(ValueError):
            sapo_policy_loss(logp.detach(), old_logp, advantages, mask, tau_pos=0.0)
        with self.assertRaises(ValueError):
            sapo_policy_loss(logp.detach(), old_logp, advantages, mask, tau_neg=-1.0)

    def test_sapo_trainer_cpu_smoke(self):
        torch.manual_seed(13)
        policy = _tiny_policy()
        before = copy.deepcopy(policy.state_dict())
        optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-2)
        trainer = SAPOTrainer(
            policy, optimizer, [[1, 2], [3, 4]], _toy_reward,
            eos=0, group_size=3, max_new_tokens=4, batch_size=2, tau_pos=1.0, tau_neg=1.5,
        )
        steps = list(trainer.fit())
        self.assertEqual([step for step, _ in steps], [1])
        self.assertTrue(torch.isfinite(steps[0][1]))
        self.assertTrue(any(not torch.equal(policy.state_dict()[k], before[k]) for k in before))


class RLOOTests(unittest.TestCase):
    def test_rloo_advantages_and_sequence_logp_sum_loss(self):
        with self.assertRaises(ValueError):
            rloo_advantages(torch.tensor([[1.0]]))

        rewards = torch.tensor([[1.0, 2.0, 6.0], [4.0, 4.0, 4.0]], requires_grad=True)
        advantages = rloo_advantages(rewards)
        self.assertFalse(advantages.requires_grad)
        torch.testing.assert_close(advantages, torch.tensor([[-3.0, -1.5, 4.5], [0.0, 0.0, 0.0]]))

        logp = torch.tensor(
            [[-1.0, -2.0, -10.0], [-0.5, -0.5, -0.5]], dtype=torch.float64, requires_grad=True
        )
        mask = torch.tensor([[True, True, False], [True, True, True]])
        adv = torch.tensor([2.0, -1.0], dtype=torch.float64)
        loss = rloo_policy_loss(logp, adv, mask)
        # Whole-sequence sums: row0 = -3.0, row1 = -1.5 (NOT divided by token length).
        expected = -((2.0 * -3.0) + (-1.0 * -1.5)) / 2.0
        self.assertAlmostEqual(loss.item(), expected, places=7)
        loss.backward()
        self.assertEqual(logp.grad[0, 2].item(), 0.0)
        self.assertAlmostEqual(logp.grad[0, 0].item(), -2.0 / 2.0, places=7)
        self.assertAlmostEqual(logp.grad[1, 0].item(), 1.0 / 2.0, places=7)

    def test_rloo_trainer_rejects_group_size_one_and_cpu_smoke(self):
        policy = _tiny_policy()
        optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-2)
        with self.assertRaises(ValueError):
            RLOOTrainer(policy, optimizer, [[1, 2]], _toy_reward, eos=0, group_size=1)

        torch.manual_seed(17)
        before = copy.deepcopy(policy.state_dict())
        trainer = RLOOTrainer(
            policy, optimizer, [[1, 2], [3, 4]], _toy_reward,
            eos=0, group_size=3, max_new_tokens=4, batch_size=2,
        )
        steps = list(trainer.fit())
        self.assertEqual([step for step, _ in steps], [1])
        self.assertTrue(torch.isfinite(steps[0][1]))
        self.assertTrue(any(not torch.equal(policy.state_dict()[k], before[k]) for k in before))


class OPDTests(unittest.TestCase):
    def test_opd_loss_exact_reverse_kl_and_masking(self):
        student = torch.tensor(
            [[[0.0, math.log(3.0)], [1.0, 2.0]], [[0.0, 0.0], [5.0, -5.0]]],
            dtype=torch.float64,
            requires_grad=True,
        )
        teacher = torch.tensor(
            [[[math.log(3.0), 0.0], [10.0, -10.0]], [[0.0, 0.0], [0.0, 0.0]]],
            dtype=torch.float64,
            requires_grad=True,
        )
        mask = torch.tensor([[True, False], [True, True]])

        # Zero KL when student == teacher + constant shift.
        zero_loss = opd_loss(student.detach(), student.detach() + 3.0, mask)
        self.assertAlmostEqual(zero_loss.item(), 0.0, places=12)

        loss = opd_loss(student, teacher, mask)
        # Row 0 valid token 0: p = [0.25, 0.75], q = [0.75, 0.25] -> KL = 0.25*log(1/3) + 0.75*log(3) = 0.5*log(3)
        kl_00 = 0.5 * math.log(3.0)
        # Row 1 token 0: p = q = [0.5, 0.5] -> KL = 0
        # Row 1 token 1: p = softmax([5, -5]), q = [0.5, 0.5]
        p1 = 1.0 / (1.0 + math.exp(-10.0))
        p2 = 1.0 - p1
        kl_11 = p1 * math.log(p1 / 0.5) + p2 * math.log(p2 / 0.5)
        expected = (kl_00 / 1.0 + (0.0 + kl_11) / 2.0) / 2.0
        self.assertAlmostEqual(loss.item(), expected, places=7)

        loss.backward()
        self.assertIsNone(teacher.grad)
        torch.testing.assert_close(student.grad[0, 1], torch.zeros(2, dtype=torch.float64))

        with self.assertRaises(ValueError):
            opd_loss(student.detach(), torch.zeros(2, 2, 3, dtype=torch.float64), mask)

    def test_opd_trainer_freezes_teacher_validates_vocab_and_cpu_smoke(self):
        student = _tiny_policy(seed=1, vocab_size=16)
        teacher = _tiny_policy(seed=2, vocab_size=16)
        wrong_vocab_teacher = _tiny_policy(seed=3, vocab_size=12)
        optimizer = torch.optim.AdamW(student.parameters(), lr=1e-2)

        with self.assertRaises(ValueError):
            OPDTrainer(student, student, optimizer, [[1, 2]], eos=0)
        with self.assertRaises(ValueError):
            OPDTrainer(student, copy.copy(student), optimizer, [[1, 2]], eos=0)
        with self.assertRaises(ValueError):
            OPDTrainer(student, wrong_vocab_teacher, optimizer, [[1, 2]], eos=0)

        student_before = copy.deepcopy(student.state_dict())
        teacher_before = copy.deepcopy(teacher.state_dict())
        teacher_modes = []
        trainer = OPDTrainer(
            student, teacher, optimizer, [[1, 2], [3, 4]],
            eos=0, group_size=2, max_new_tokens=4, batch_size=2,
        )
        with teacher.register_forward_pre_hook(
            lambda model, _args: teacher_modes.append((model.training, torch.is_grad_enabled()))
        ):
            steps = list(trainer.fit())

        self.assertEqual([step for step, _ in steps], [1])
        self.assertGreater(steps[0][1].item(), 0.0)
        self.assertEqual(teacher_modes, [(False, False)])
        self.assertTrue(any(not torch.equal(student.state_dict()[k], student_before[k]) for k in student_before))
        for key, value in teacher.state_dict().items():
            torch.testing.assert_close(value, teacher_before[key], rtol=0, atol=0)
        self.assertTrue(all(param.grad is None for param in teacher.parameters()))
        self.assertTrue(all(not param.requires_grad for param in teacher.parameters()))


class PPOTests(unittest.TestCase):
    def test_compute_gae_matches_hand_calculation_for_eos_and_truncation(self):
        # Sequence layout: [prompt_masked, step0, step1, step2, right_pad_masked]
        # Row 0 (EOS terminated, bootstrap = 0.0): r = [0, 0, 1.0], V = [0.2, 0.4, 0.5], gamma=1.0, lam=0.5
        #   t=2: d2 = 1.0 + 0 - 0.5 = 0.5,  A2 = 0.5,   R2 = 1.0
        #   t=1: d1 = 0 + 0.5 - 0.4 = 0.1,  A1 = 0.35,  R1 = 0.75
        #   t=0: d0 = 0 + 0.4 - 0.2 = 0.2,  A0 = 0.375, R0 = 0.575
        # Row 1 (truncated, bootstrap = 0.6): r = [0, 0, 0.0], V = [0.2, 0.4, 0.5], gamma=1.0, lam=0.5
        #   t=2: d2 = 0 + 0.6 - 0.5 = 0.1,  A2 = 0.1,   R2 = 0.6
        #   t=1: d1 = 0 + 0.5 - 0.4 = 0.1,  A1 = 0.15,  R1 = 0.55
        #   t=0: d0 = 0 + 0.4 - 0.2 = 0.2,  A0 = 0.275, R0 = 0.475
        mask = torch.tensor(
            [[False, True, True, True, False], [False, True, True, True, False]]
        )
        rewards = torch.tensor(
            [[9.0, 0.0, 0.0, 1.0, 9.0], [9.0, 0.0, 0.0, 0.0, 9.0]], dtype=torch.float64
        )
        values = torch.tensor(
            [[7.0, 0.2, 0.4, 0.5, 7.0], [7.0, 0.2, 0.4, 0.5, 7.0]], dtype=torch.float64
        )
        bootstrap = torch.tensor([0.0, 0.6], dtype=torch.float64)

        advantages, returns = compute_gae(rewards, values, mask, bootstrap, gamma=1.0, gae_lambda=0.5)
        expected_adv = torch.tensor(
            [[0.0, 0.375, 0.35, 0.5, 0.0], [0.0, 0.275, 0.15, 0.1, 0.0]], dtype=torch.float64
        )
        expected_ret = torch.tensor(
            [[0.0, 0.575, 0.75, 1.0, 0.0], [0.0, 0.475, 0.55, 0.6, 0.0]], dtype=torch.float64
        )
        torch.testing.assert_close(advantages, expected_adv, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(returns, expected_ret, rtol=1e-12, atol=1e-12)

    def test_ppo_loss_clipping_value_loss_and_masking(self):
        old_logp = torch.zeros(1, 3, dtype=torch.float64)
        logp = torch.tensor([[math.log(1.5), math.log(1.1), 3.0]], dtype=torch.float64, requires_grad=True)
        values = torch.tensor([[0.5, 1.0, 9.0]], dtype=torch.float64, requires_grad=True)
        returns = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64)
        advantages = torch.tensor([[2.0, -1.0, 5.0]], dtype=torch.float64)
        mask = torch.tensor([[True, True, False]])

        loss = ppo_loss(logp, old_logp, values, returns, advantages, mask, clip_eps=0.2, value_coef=0.5)
        pg = (-(1.2 * 2.0) + -(1.1 * -1.0)) / 2.0
        vf = (0.5 * (0.5 - 1.0) ** 2 + 0.5 * (1.0 - 0.0) ** 2) / 2.0
        self.assertAlmostEqual(loss.item(), pg + 0.5 * vf, places=7)

        loss.backward()
        # Token 0 clipped (ratio 1.5 > 1.2 with A > 0), token 2 masked -> both have 0 policy grad.
        self.assertEqual(logp.grad[0, 0].item(), 0.0)
        self.assertEqual(logp.grad[0, 2].item(), 0.0)
        self.assertEqual(values.grad[0, 2].item(), 0.0)
        self.assertNotEqual(logp.grad[0, 1].item(), 0.0)
        self.assertNotEqual(values.grad[0, 0].item(), 0.0)

    def test_ppo_trainer_keeps_old_logp_fixed_across_update_epochs_and_bootstraps_truncation(self):
        eos = 0
        actor_critic = PolicyWithValueHead(_tiny_policy())
        with self.assertRaises(TypeError):
            PPOTrainer(_tiny_policy(), torch.optim.SGD(actor_critic.parameters(), lr=0.01), [[1, 2]], _toy_reward, eos=eos)

        optimizer = torch.optim.SGD(actor_critic.parameters(), lr=0.05)
        # Two completions for prompt [1, 2]: one ends with EOS [3, 0], one truncates at max_new_tokens=3 [4, 5, 6].
        scripted = [[3, 0], [4, 5, 6]]
        idx = 0

        def fake_generate(model, prompt_ids, max_new_tokens, eos_id=None, temperature=1.0, use_cache=False):
            nonlocal idx
            comp = scripted[idx]
            idx += 1
            return torch.tensor([[*prompt_ids[0].tolist(), *comp]], dtype=torch.long, device=prompt_ids.device)

        trainer = PPOTrainer(
            actor_critic,
            optimizer,
            [[1, 2]],
            lambda _p, c: 1.0 if c[-1] == eos else 0.0,
            eos=eos,
            group_size=2,
            max_new_tokens=3,
            batch_size=1,
            update_epochs=2,
            bootstrap_on_truncation=True,
        )

        seen_old_logp = []
        seen_curr_logp = []
        orig_loss_fn = trainer.loss_fn

        def spy_loss_fn(model, inputs, targets, mask, old_logp, advantages, returns, ref_logp):
            seen_old_logp.append(old_logp.clone())
            with torch.no_grad():
                logits, _ = model(inputs)
                seen_curr_logp.append(logits.detach().clone())
            return orig_loss_fn(model, inputs, targets, mask, old_logp, advantages, returns, ref_logp)

        with patch("posttraining.posttrainer.generate", side_effect=fake_generate):
            trainer.loss_fn = spy_loss_fn
            steps = list(trainer.fit())

        self.assertEqual([step for step, _ in steps], [1, 2])
        self.assertTrue(all(torch.isfinite(loss) for _, loss in steps))
        # old_logp stays bitwise identical across update_epochs while the policy logits actually change.
        torch.testing.assert_close(seen_old_logp[0], seen_old_logp[1], rtol=0, atol=0)
        self.assertFalse(torch.equal(seen_curr_logp[0], seen_curr_logp[1]))

    def test_ppo_trainer_real_generate_cpu_smoke(self):
        torch.manual_seed(19)
        actor_critic = PolicyWithValueHead(_tiny_policy())
        before = copy.deepcopy(actor_critic.state_dict())
        optimizer = torch.optim.AdamW(actor_critic.parameters(), lr=1e-2)
        trainer = PPOTrainer(
            actor_critic,
            optimizer,
            [[1, 2], [3, 4]],
            _toy_reward,
            eos=0,
            group_size=2,
            max_new_tokens=4,
            batch_size=2,
            update_epochs=2,
        )
        steps = list(trainer.fit())
        self.assertEqual([step for step, _ in steps], [1, 2])
        self.assertTrue(all(torch.isfinite(loss) for _, loss in steps))
        # Both policy and value_head parameters updated.
        self.assertTrue(
            any(not torch.equal(actor_critic.state_dict()[k], before[k]) for k in before if k.startswith("policy."))
        )
        self.assertTrue(
            any(not torch.equal(actor_critic.state_dict()[k], before[k]) for k in before if k.startswith("value_head."))
        )

    def test_value_head_matches_policy_dtype_and_ppo_caches_ref_logp(self):
        policy = _tiny_policy().double()
        actor_critic = PolicyWithValueHead(policy)
        self.assertEqual(actor_critic.value_head.weight.dtype, torch.float64)
        self.assertEqual(actor_critic.value_head.weight.device, policy.lm_head.weight.device)
        logits, values = actor_critic(torch.tensor([[1, 2, 3]]))
        self.assertEqual(logits.dtype, torch.float64)
        self.assertEqual(values.dtype, torch.float64)

        base = _tiny_policy()
        ref = copy.deepcopy(base)
        ac = PolicyWithValueHead(base)
        optimizer = torch.optim.SGD(ac.parameters(), lr=0.02)
        ref_calls = []
        trainer = PPOTrainer(
            ac, optimizer, [[1, 2]], _toy_reward,
            eos=0, group_size=2, max_new_tokens=3, batch_size=1,
            update_epochs=3, ref_model=ref, kl_coef=0.1,
        )
        with ref.register_forward_pre_hook(lambda m, _a: ref_calls.append(m.training)):
            steps = list(trainer.fit())
        self.assertEqual(len(steps), 3)
        self.assertEqual(ref_calls, [False])

    def test_rloo_and_opd_skip_unused_old_logp_forward(self):
        self.assertFalse(RLOOTrainer.compute_old_logp)
        self.assertFalse(OPDTrainer.compute_old_logp)


if __name__ == "__main__":
    unittest.main()
