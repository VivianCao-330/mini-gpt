"""MoE contract tests; enable after completing the guided model.py changes.
Run: .venv/bin/python -m unittest tests.test_moe -v
"""
import unittest
from copy import deepcopy
import torch
import torch.nn.functional as F
from models.gpt import GPT, MoEFeedForward, build_ffn
from engines.losses import loss
from models.gpt import moe_model_kwargs


def make_model(**kwargs):
    config = dict(vocab_size=23, d_model=16, n_heads=4, d_ff=24,
                  n_layers=2, use_moe=True, num_selectable_experts=3,
                  num_shared_experts=1, top_k=2, moe_aux_weight=0.01)
    config.update(kwargs)
    return GPT(**config)


class TestMoE(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        torch.set_num_threads(1)

    def test_dispatch_matches_dense_reference_and_gradients(self):
        for activation in ('relu', 'swiglu'):
            with self.subTest(activation=activation):
                layer = MoEFeedForward(8, 12, num_selectable_experts=3,
                                      num_shared_experts=1, top_k=2,
                                      activation=activation)
                ref = deepcopy(layer)
                x = torch.randn(2, 3, 8, requires_grad=True)
                xr = x.detach().clone().requires_grad_()
                out, aux = layer(x)
                p = ref.router(xr).float().softmax(-1)
                weights, ids = p.topk(2, dim=-1)
                expected = torch.zeros_like(xr)
                for e, expert in enumerate(ref.experts):
                    w = (weights * (ids == e)).sum(-1, keepdim=True)
                    expected = expected + expert(xr) * w
                for expert in ref.shared_experts:
                    expected = expected + expert(xr)
                load = F.one_hot(ids, 3).float().mean((0, 1, 2))
                expected_aux = 3 * (p.mean((0, 1)) * load).sum()
                torch.testing.assert_close(out, expected)
                torch.testing.assert_close(aux, expected_aux)
                (out.square().mean() + .1 * aux).backward()
                (expected.square().mean() + .1 * expected_aux).backward()
                torch.testing.assert_close(x.grad, xr.grad)
                for (name, a), (_, b) in zip(layer.named_parameters(), ref.named_parameters()):
                    if b.grad is not None:
                        self.assertIsNotNone(a.grad, name)
                        torch.testing.assert_close(a.grad, b.grad)

    def test_only_selected_rows_are_processed(self):
        layer = MoEFeedForward(8, 12, num_selectable_experts=3,
                              num_shared_experts=0, top_k=2)
        counts = []
        hooks = [e.register_forward_pre_hook(
            lambda module, args: counts.append(args[0].shape[0])
        ) for e in layer.experts]
        try:
            layer(torch.randn(2, 5, 8))
        finally:
            for h in hooks:
                h.remove()
        self.assertEqual(sum(counts), 2 * 5 * 2)

    def test_top_one_router_gets_gradient(self):
        layer = MoEFeedForward(8, 12, num_selectable_experts=3,
                              num_shared_experts=0, top_k=1)
        out, _ = layer(torch.randn(2, 4, 8))
        out.square().mean().backward()
        self.assertGreater(layer.router.weight.grad.abs().sum().item(), 0)

    def test_validation(self):
        for options in (dict(top_k=0), dict(top_k=4), dict(top_k=True),
                        dict(num_shared_experts=-1), dict(num_shared_experts=True),
                        dict(num_selectable_experts=0)):
            c = dict(num_selectable_experts=3, num_shared_experts=1, top_k=2)
            c.update(options)
            with self.subTest(options=options), self.assertRaises(ValueError):
                MoEFeedForward(8, 12, **c)

    def test_dense_defaults_and_return_contract(self):
        self.assertIsNotNone(build_ffn(8, 12).fc1.bias)
        self.assertIsNone(build_ffn(8, 12, 'swiglu').gate_proj.bias)
        m = make_model(use_moe=False)
        x = torch.randint(23, (2, 5))
        plain = m(x)
        logits, aux = m(x, return_aux_loss=True)
        torch.testing.assert_close(plain, logits)
        self.assertEqual(aux.item(), 0)
        self.assertEqual(moe_model_kwargs({}), {})

    def test_cached_decode_matches_full(self):
        m = make_model().eval()
        x = torch.randint(23, (2, 5))
        with torch.no_grad():
            full = m(x)
            _, cache = m(x[:, :-1], use_cache=True)
            tail, cache, aux = m(x[:, -1:], past_key_values=cache,
                                 use_cache=True, return_aux_loss=True)
        torch.testing.assert_close(tail, full[:, -1:], atol=1e-5, rtol=1e-5)
        self.assertTrue(torch.isfinite(aux))
        self.assertEqual(len(cache), 2)

    def test_training_loss_and_checkpointed_mtp(self):
        plain = make_model(mtp_block_num=1)
        checked = deepcopy(plain)
        checked.use_checkpoint = True
        tokens = torch.randint(23, (2, 6))
        x, y = tokens[:, :-1], tokens[:, 1:]
        a, parts = loss(plain, x, y, use_mtp=True, return_parts=True)
        expected = (parts['main_loss'] + plain.mtp_weight * parts['mtp_loss']
                    + plain.moe_aux_weight * parts['moe_aux_loss'])
        torch.testing.assert_close(a.detach(), expected)
        b = loss(checked, x, y, use_mtp=True)
        torch.testing.assert_close(a, b)
        a.backward()
        b.backward()
        for (name, p), (_, q) in zip(plain.named_parameters(), checked.named_parameters()):
            if p.grad is not None:
                self.assertIsNotNone(q.grad, name)
                torch.testing.assert_close(p.grad, q.grad)
        plain.eval()
        with torch.no_grad():
            validation, parts = loss(plain, x, y, return_parts=True)
        torch.testing.assert_close(validation, parts['main_loss'])
        self.assertEqual(parts['moe_aux_loss'].item(), 0)


if __name__ == '__main__':
    unittest.main()
