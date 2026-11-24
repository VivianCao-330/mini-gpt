"""Coverage, resume and runner integration for the standard Muon recipe."""
import contextlib
import copy
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch

import engines.losses as experiments
from engines.optimizers import HybridOptimizer
from models.gpt import GPT


def model(**kwargs):
    return GPT(vocab_size=32, d_model=16, n_heads=2, d_ff=32,
               n_layers=1, **kwargs)


class OptimizerTests(unittest.TestCase):
    def test_partition_covers_dense_mtp_and_moe_once(self):
        for kwargs in ({}, {"mtp_block_num": 1},
                       {"use_moe": True, "num_selectable_experts": 2, "top_k": 1}):
            with self.subTest(kwargs=kwargs):
                net = model(**kwargs)
                opt = HybridOptimizer(net, muon_lr=0.008, aux_lr=0.001)
                assigned = [id(p) for g in opt.param_groups for p in g["params"]]
                self.assertEqual(len(assigned), len(set(assigned)))
                self.assertEqual(set(assigned), {id(p) for p in net.parameters()})
                for name, param in net.named_parameters():
                    expected = ("muon" if name.startswith("blocks.") and param.ndim == 2
                                else "adamw_matrix" if param.ndim >= 2 else "adamw_vector")
                    self.assertEqual(opt.partition[name], expected)
                self.assertEqual([g["weight_decay"] for g in opt.param_groups], [.01, .01, 0])
                self.assertEqual(opt.optimizers[1].defaults["betas"], (.9, .95))

    def test_resume_restores_both_optimizers_and_matches_next_update(self):
        torch.manual_seed(12)
        first = model()
        opt = HybridOptimizer(first, muon_lr=.008, aux_lr=.001)
        for p in first.parameters():
            p.grad = torch.randn_like(p)
        opt.step()
        restored = copy.deepcopy(first)
        resumed = HybridOptimizer(restored, muon_lr=.02, aux_lr=.003)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"state.pt"
            torch.save(opt.state_dict(), path)
            resumed.load_state_dict(torch.load(path, weights_only=True))
        self.assertTrue(all(o.state for o in resumed.optimizers))
        self.assertEqual([g["peak_lr"] for g in resumed.param_groups], [.008, .001, .001])
        for left, right in zip(first.parameters(), restored.parameters()):
            grad = torch.randn_like(left)
            left.grad, right.grad = grad.clone(), grad.clone()
        opt.step()
        resumed.step()
        for left, right in zip(first.parameters(), restored.parameters()):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        invalid = opt.state_dict()
        invalid["partition"] = {}
        with self.assertRaisesRegex(ValueError, "partition"):
            resumed.load_state_dict(invalid)

    def test_muon_skips_parameters_without_gradient(self):
        from engines.optimizers import SingleDeviceMuon

        active = torch.nn.Parameter(torch.randn(4, 4))
        idle = torch.nn.Parameter(torch.randn(4, 4))
        idle_before = idle.detach().clone()
        active.grad = torch.randn_like(active)
        opt = SingleDeviceMuon([active, idle], lr=0.02, weight_decay=0.01)
        opt.step()
        self.assertIsNone(idle.grad)
        self.assertNotIn(idle, opt.state)
        torch.testing.assert_close(idle, idle_before, rtol=0, atol=0)
        self.assertIn(active, opt.state)



if __name__ == "__main__":
    unittest.main()
