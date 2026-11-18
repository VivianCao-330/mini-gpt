import unittest
import torch
from models.gpt import MoEFeedForward
from pretraining.execution import CompiledSwiGLU, ExpertBatchedMoE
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




if __name__ == '__main__':
    unittest.main()
