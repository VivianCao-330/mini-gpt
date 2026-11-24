import unittest
from unittest.mock import patch
import torch
from models.gpt import CausalSelfAttention, MoEFeedForward, SwiGLUFeedForward, moe_model_kwargs
from models.execution import (
    Attention,
    CompiledSwiGLU,
    ExpertBatchedMoE,
    ProfiledBlock,
    build_compiled_swiglu,
)
from pretraining.model import PretrainingGPT



class FastMoETest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_forward_backward_and_routing(self):
        for k in (1, 2, 4):
            for tied in (False, True):
                with self.subTest(k=k, tied=tied):
                    torch.manual_seed(19)
                    a = MoEFeedForward(16, 24, 4, 1, activation='swiglu', top_k=k).double()
                    if tied:
                        with torch.no_grad():
                            a.router.weight.zero_()
                    b = ExpertBatchedMoE(16, 24, 4, 1, activation='swiglu', top_k=k).double()
                    b.load_state_dict(a.state_dict())
                    xa = torch.randn(3, 7, 16, dtype=torch.double, requires_grad=True)
                    xb = xa.detach().clone().requires_grad_(True)
                    ya, aa = a(xa)
                    yb, ab = b(xb)
                    torch.testing.assert_close(ya, yb, rtol=1e-10, atol=1e-10)
                    torch.testing.assert_close(aa, ab, rtol=0, atol=0)
                    (ya.square().sum() + .01 * aa).backward()
                    (yb.square().sum() + .01 * ab).backward()
                    torch.testing.assert_close(xa.grad, xb.grad, rtol=1e-9, atol=1e-10)
                    for (name, pa), (_, pb) in zip(a.named_parameters(), b.named_parameters()):
                        self.assertEqual(pa.grad is None, pb.grad is None, name)
                        if pa.grad is not None:
                            torch.testing.assert_close(pa.grad, pb.grad, rtol=1e-9, atol=1e-10)
                    for key in ('expert_counts', 'expert_load', 'expert_importance'):
                        torch.testing.assert_close(a.router_stats[key], b.router_stats[key], rtol=0, atol=0)

    def test_execution_choice_preserves_checkpoint_schema(self):
        c = dict(vocab_size=257, d_model=16, n_heads=4, n_kv_heads=2,
                 d_ff=24, expert_d_ff=12, n_layers=4, num_experts=4, top_k=2)
        torch.manual_seed(19)
        state = PretrainingGPT(c).state_dict()
        torch.manual_seed(19)
        model = PretrainingGPT(c, moe_backend='expert_batched', compile_ffn=True)
        self.assertIsInstance(model.blocks[1].ffn, ExpertBatchedMoE)
        self.assertIsInstance(model.blocks[0].ffn, CompiledSwiGLU)
        self.assertIsInstance(model.blocks[1].ffn.experts[0], CompiledSwiGLU)
        self.assertEqual(list(state), list(model.state_dict()))
        for name, parameter in model.state_dict().items():
            torch.testing.assert_close(parameter, state[name], rtol=0, atol=0)
        model.load_state_dict(state, strict=True)

    def test_compiled_swiglu_preserves_bias_and_rejects_other_activations(self):
        with self.assertRaisesRegex(ValueError, "swiglu"):
            build_compiled_swiglu(16, 24, activation='relu', ffn_bias=False)
        torch.manual_seed(7)
        reference = SwiGLUFeedForward(16, 24, bias=True)
        compiled = build_compiled_swiglu(16, 24, activation='swiglu', ffn_bias=True)
        compiled.load_state_dict(reference.state_dict(), strict=True)
        x = torch.randn(2, 5, 16)
        with patch('models.execution._compiled_swiglu', None), \
             patch('models.execution.torch.compile', side_effect=lambda fn, **kw: fn):
            actual = compiled(x)
        torch.testing.assert_close(actual, reference(x))

    def test_execution_attention_and_profiled_block_support_general_options(self):
        torch.manual_seed(11)
        x = torch.randn(2, 6, 16)
        for kwargs in (
            dict(use_rope=False, qk_norm=False, sliding_window=None),
            dict(use_rope=True, qk_norm=False, sliding_window=3),
        ):
            with self.subTest(**kwargs):
                ref = CausalSelfAttention(16, 4, n_kv_heads=2, **kwargs)
                fast = Attention(16, 4, n_kv_heads=2, backend='sdpa', **kwargs)
                fast.load_state_dict(ref.state_dict(), strict=True)
                torch.testing.assert_close(fast(x), ref(x), rtol=2e-5, atol=2e-6)
        block = ProfiledBlock(16, 4, 24, use_ffn_norm=False, activation='swiglu')
        out, cache, aux = block(x)
        self.assertEqual(out.shape, x.shape)
        self.assertIsNone(cache)
        self.assertEqual(aux.item(), 0.0)
        self.assertEqual(moe_model_kwargs({'use_moe': True})['num_selectable_experts'], 8)
        pre = dict(vocab_size=32, d_model=16, n_heads=4, n_kv_heads=2,
                   d_ff=24, expert_d_ff=12, n_layers=2, num_experts=4, top_k=2)
        self.assertEqual(PretrainingGPT(pre, backend='triton').blocks[0].attention.backend, 'triton')




if __name__ == '__main__':
    unittest.main()
