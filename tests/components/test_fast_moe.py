import unittest
from unittest.mock import patch
import torch
from kernels.attention import attention
from models.execution import CompiledSwiGLU, ExpertBatchedMoE, build_compiled_swiglu
from models.gpt import CausalSelfAttention, MoEFeedForward, SwiGLUFeedForward, TransformerBlock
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

    def test_shared_attention_uses_full_sequence_backend_only_without_cache_or_window(self):
        torch.manual_seed(11)
        x = torch.randn(2, 6, 16)
        for window, use_cache in ((None, False), (None, True), (3, False), (3, True)):
            with self.subTest(window=window, use_cache=use_cache):
                kwargs = dict(use_rope=window is not None, sliding_window=window)
                ref = CausalSelfAttention(16, 4, n_kv_heads=2, **kwargs)
                fast = CausalSelfAttention(16, 4, n_kv_heads=2, full_sequence_backend='sdpa', **kwargs)
                fast.load_state_dict(ref.state_dict(), strict=True)
                with patch('models.gpt.attention_core', wraps=attention) as core:
                    actual = fast(x, use_cache=use_cache)
                full_sequence = window is None and not use_cache
                self.assertEqual(core.call_args.kwargs['backend'], 'sdpa' if full_sequence else 'manual')
                self.assertEqual(core.call_args.kwargs['enable_gqa'], full_sequence)
                self.assertEqual(core.call_args.args[1].shape[1], 2 if full_sequence else 4)
                torch.testing.assert_close(actual, ref(x, use_cache=use_cache), rtol=2e-5, atol=2e-6)

    def test_pretraining_profiles_the_shared_blocks(self):
        pre = dict(vocab_size=32, d_model=16, n_heads=4, n_kv_heads=2,
                   d_ff=24, expert_d_ff=12, n_layers=2, num_experts=4, top_k=2)
        model = PretrainingGPT(pre, backend='sdpa')
        self.assertIs(type(model.blocks[0]), TransformerBlock)
        self.assertIs(type(model.blocks[0].attention), CausalSelfAttention)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as trace:
            model(torch.tensor([[1, 2, 3]]))
        events = {event.key: event.count for event in trace.key_averages()}
        for name, count in dict(attention_with_projections=2, attention_core=2, dense_MLP=1, MoE_MLP=1).items():
            self.assertEqual(events[name], count)




if __name__ == '__main__':
    unittest.main()
