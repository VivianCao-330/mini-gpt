"""Checks for DPO alignment, scoring and the public training entry point."""

import copy
import math
import unittest

import torch

from models.gpt import GPT
from posttraining.algorithms import (
    IGNORE_LABEL,
    collate_next_token,
    completion_example,
    dpo_loss,
    token_logprobs,
)
from posttraining.posttrainer import DPOTrainer


def _tiny_policy():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2026)
        return GPT(vocab_size=16, d_model=16, n_heads=2, d_ff=32, n_layers=1)


@torch.no_grad()
def _answer_logp(model, prompt, answer, eos):
    sequence = torch.tensor([*prompt, *answer, eos])
    logits = model(sequence[:-1].unsqueeze(0))[0]
    positions = torch.arange(len(prompt) - 1, logits.size(0))
    return logits.log_softmax(-1)[positions, sequence[positions + 1]].sum().item()


class DPOTests(unittest.TestCase):
    def test_completion_aligns_answer_and_adds_eos_once(self):
        for completion in ([3, 4], [3, 4, 0]):
            with self.subTest(completion=completion):
                original = completion.copy()
                inputs, targets, mask = completion_example([1, 2], completion, eos=0)
                self.assertEqual(inputs.tolist(), [1, 2, 3, 4])
                self.assertEqual(targets.tolist(), [IGNORE_LABEL, 3, 4, 0])
                self.assertEqual(mask.tolist(), [False, True, True, True])
                self.assertEqual(completion, original)

        _, targets, mask = completion_example([1], [], eos=0)
        self.assertEqual(targets.tolist(), [0])
        self.assertEqual(mask.tolist(), [True])

    def test_empty_prompt_requires_a_context_token(self):
        with self.assertRaises(ValueError):
            completion_example([], [3, 4], eos=0)

    def test_shared_collate_keeps_eos_distinct_from_padding(self):
        rows = [completion_example([1, 2], [3, 4], 0)[:2], completion_example([5], [6], 0)[:2]]
        inputs, targets = collate_next_token(rows, eos=0)
        self.assertEqual(inputs.tolist(), [[1, 2, 3, 4], [5, 6, 0, 0]])
        self.assertEqual(targets.tolist(), [[IGNORE_LABEL, 3, 4, 0], [6, 0, IGNORE_LABEL, IGNORE_LABEL]])

    def test_token_logprobs_keep_positions_and_mask_gradients(self):
        logits = torch.tensor(
            [[[0.0, 0.0], [0.0, math.log(3)], [math.log(3), 0.0]]],
            dtype=torch.float64,
            requires_grad=True,
        )
        targets = torch.tensor([[-100, 1, 0]])
        mask = torch.tensor([[False, True, True]])
        values = token_logprobs(logits, targets, mask)
        expected = logits.new_tensor([[0.0, math.log(0.75), math.log(0.75)]])
        torch.testing.assert_close(values, expected)
        values.sum().backward()
        torch.testing.assert_close(logits.grad[0, 0], torch.zeros_like(logits.grad[0, 0]))
        self.assertEqual(targets.tolist(), [[-100, 1, 0]])

    def test_dpo_loss_matches_pair_mean_and_gradient_signs(self):
        chosen = torch.tensor([-2.0, -3.0], dtype=torch.float64, requires_grad=True)
        rejected = torch.tensor([-4.0, -2.0], dtype=torch.float64, requires_grad=True)
        ref_chosen = torch.tensor([-3.0, -2.0], dtype=torch.float64)
        ref_rejected = torch.tensor([-4.0, -2.0], dtype=torch.float64)
        loss = dpo_loss(chosen, rejected, ref_chosen, ref_rejected, beta=0.4)
        expected = (math.log1p(math.exp(-0.4)) + math.log1p(math.exp(0.4))) / 2
        self.assertEqual(loss.ndim, 0)
        self.assertAlmostEqual(loss.item(), expected)
        loss.backward()
        self.assertTrue((chosen.grad < 0).all())
        self.assertTrue((rejected.grad > 0).all())

    def test_dpo_loss_swapping_chosen_and_rejected_negates_margin(self):
        chosen = torch.tensor([-1.5], dtype=torch.float64)
        rejected = torch.tensor([-3.0], dtype=torch.float64)
        ref_chosen = torch.tensor([-2.0], dtype=torch.float64)
        ref_rejected = torch.tensor([-2.5], dtype=torch.float64)
        beta = 0.5
        loss_forward = dpo_loss(chosen, rejected, ref_chosen, ref_rejected, beta=beta)
        loss_swapped = dpo_loss(rejected, chosen, ref_rejected, ref_chosen, beta=beta)
        # softplus(-m) - softplus(m) == -m, so swapping negates margin m.
        expected_margin = beta * ((chosen - rejected) - (ref_chosen - ref_rejected))
        torch.testing.assert_close(loss_swapped - loss_forward, expected_margin.squeeze(0))

    def test_runner_rejects_the_policy_itself_as_reference(self):
        policy = _tiny_policy()
        optimizer = torch.optim.SGD(policy.parameters(), lr=0.01)
        with self.assertRaises(ValueError):
            DPOTrainer(policy, policy, optimizer, [([1], [2], [3])], eos=0)

    def test_runner_rejects_reference_that_shares_policy_parameters(self):
        policy = _tiny_policy()
        reference = copy.copy(policy)
        self.assertIsNot(policy, reference)
        self.assertIs(next(policy.parameters()), next(reference.parameters()))
        # Setup should reject the alias before it reads even the first training batch.
        optimizer = torch.optim.SGD(policy.parameters(), lr=0.01)
        with self.assertRaises(ValueError):
            DPOTrainer(policy, reference, optimizer, [([1], [2], [3])], eos=0)

    def test_runner_scores_pairs_and_updates_only_the_policy(self):
        eos, beta = 0, 0.4
        examples = [
            ([1, 2], [3, 4], [6]),
            ([5], [8], [9, 10]),
            ([7], [11, 12], [13]),
            ([14], [3], [15, 4]),
        ]
        examples_by_first_token = {prompt[0]: (prompt, chosen, rejected) for prompt, chosen, rejected in examples}
        policy = _tiny_policy()
        policy_before = copy.deepcopy(policy).eval()
        reference = copy.deepcopy(policy)
        with torch.no_grad():
            reference.lm_head.weight.mul_(0.4)
        reference_before = copy.deepcopy(reference.state_dict())
        optimizer = torch.optim.SGD(policy.parameters(), lr=0.02)
        trainer = DPOTrainer(policy, reference, optimizer, examples, eos=eos, batch_size=3, beta=beta)
        policy_batches, reference_modes = [], []
        with (
            policy.register_forward_pre_hook(lambda _model, args: policy_batches.append(args[0].clone())),
            reference.register_forward_pre_hook(
                lambda model, _args: reference_modes.append((model.training, torch.is_grad_enabled()))
            ),
        ):
            steps = list(trainer.fit())

        self.assertEqual([step for step, _ in steps], [1, 2])
        self.assertEqual([batch.size(0) for batch in policy_batches], [6, 2])
        self.assertEqual(reference_modes, [(False, False), (False, False)])

        first_tokens = policy_batches[0][:, 0].tolist()
        self.assertEqual(first_tokens[::2], first_tokens[1::2])
        expected_losses = []
        for first_token in first_tokens[::2]:
            prompt, chosen, rejected = examples_by_first_token[first_token]
            policy_gap = _answer_logp(policy_before, prompt, chosen, eos) - _answer_logp(
                policy_before, prompt, rejected, eos,
            )
            reference_gap = _answer_logp(reference, prompt, chosen, eos) - _answer_logp(
                reference, prompt, rejected, eos,
            )
            expected_losses.append(math.log1p(math.exp(-beta * (policy_gap - reference_gap))))
        self.assertAlmostEqual(steps[0][1].item(), sum(expected_losses) / len(expected_losses), places=6)
        self.assertTrue(torch.isfinite(steps[1][1]))
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(policy.parameters(), policy_before.parameters())))
        for key, value in reference.state_dict().items():
            torch.testing.assert_close(value, reference_before[key], rtol=0, atol=0)
        self.assertTrue(all(parameter.grad is None for parameter in reference.parameters()))
        self.assertTrue(all(not parameter.requires_grad for parameter in reference.parameters()))

        second_epoch = list(trainer.fit())
        self.assertEqual([step for step, _ in second_epoch], [1, 2])
        self.assertTrue(all(torch.isfinite(loss) for _, loss in second_epoch))


if __name__ == "__main__":
    unittest.main()
