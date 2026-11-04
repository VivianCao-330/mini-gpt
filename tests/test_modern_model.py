"""Recipe parity, optional branches, and chunked cached decoding contracts."""
import itertools
import subprocess
import sys
import runpy
import unittest
from pathlib import Path

import torch
from model import GPT as ExperimentalGPT
from modern_model import ModernGPT, RMSNorm, SwiGLUFeedForward

DIMS = dict(vocab_size=23, d_model=16, n_heads=4, d_ff=24, n_layers=2)


class TestModernModel(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)

    def test_independent_import(self):
        script = "import sys; sys.modules['model'] = None; import modern_model; m = modern_model.ModernGPT(23,16,4,24,2); assert type(m).__bases__ == (modern_model.nn.Module,)"
        subprocess.run([sys.executable, "-c", script], check=True, cwd=Path(__file__).resolve().parents[1])

    def test_fixed_recipe_and_entry_point(self):
        model = ModernGPT(**DIMS)
        self.assertIs(runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                        'modern.model.py'))['GPT'], ModernGPT)
        for block in model.blocks:
            self.assertIsInstance(block.norm1, RMSNorm)
            self.assertIsInstance(block.norm2, RMSNorm)
            self.assertIsInstance(block.ffn, SwiGLUFeedForward)
            self.assertIsInstance(block.attention.Q_norm, RMSNorm)
            self.assertIsInstance(block.attention.K_norm, RMSNorm)
            self.assertEqual(block.attention.n_kv_heads, 4)
        for module in model.modules():
            if isinstance(module, torch.nn.Linear):
                self.assertIsNone(module.bias)
        self.assertIsNot(model.embedding.weight, model.lm_head.weight)
        with self.assertRaises(TypeError):
            ModernGPT(**DIMS, activation='relu')

    def test_logits_and_gradients_match_experimental_recipe(self):
        modern = ModernGPT(**DIMS)
        reference = ExperimentalGPT(**DIMS, activation='swiglu', ffn_bias=False,
                                    qk_norm=True, use_ffn_norm=True, use_rope=True)
        reference.load_state_dict(modern.state_dict(), strict=True)
        ids = torch.randint(23, (2, 6))
        a, b = modern(ids), reference(ids)
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        a.square().mean().backward(); b.square().mean().backward()
        for (name, p), (_, q) in zip(modern.named_parameters(), reference.named_parameters()):
            self.assertIsNotNone(p.grad, name)
            torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)

    def test_optional_combinations_and_cache_parity(self):
        ids = torch.randint(23, (2, 7))
        for moe, mtp, gqa, tied in itertools.product((False, True), repeat=4):
            with self.subTest(moe=moe, mtp=mtp, gqa=gqa, tied=tied):
                model = ModernGPT(**DIMS, use_moe=moe, mtp_block_num=int(mtp),
                                  n_kv_heads=2 if gqa else None, tied_embedding=tied,
                                  num_selectable_experts=3, top_k=2).eval()
                self.assertEqual(model.embedding.weight is model.lm_head.weight, tied)
                with torch.no_grad():
                    full = model(ids)
                    first, cache = model(ids[:, :3], use_cache=True)
                    middle, cache = model(ids[:, 3:5], past_key_values=cache, use_cache=True)
                    last, cache = model(ids[:, 5:], past_key_values=cache, use_cache=True)
                torch.testing.assert_close(torch.cat([first, middle, last], dim=1), full,
                                           rtol=1e-5, atol=1e-6)
                self.assertEqual(cache[0]['k'].shape, (2, 2 if gqa else 4, 7, 4))
                self.assertEqual(cache[0]['next_position'], 7)

    def test_optional_branches_match_reference(self):
        tokens = torch.randint(23, (2, 7))
        for moe, mtp, gqa, tied in itertools.product((False, True), repeat=4):
            with self.subTest(moe=moe, mtp=mtp, gqa=gqa, tied=tied):
                options = dict(use_moe=moe, mtp_block_num=2 if mtp else 0,
                               n_kv_heads=2 if gqa else None, tied_embedding=tied,
                               num_selectable_experts=3, top_k=2)
                model = ModernGPT(**DIMS, **options)
                reference = ExperimentalGPT(**DIMS, **options, activation='swiglu',
                                            ffn_bias=False, qk_norm=True, use_rope=True)
                reference.load_state_dict(model.state_dict(), strict=True)
                kwargs = dict(return_mtp=True, full_tokens=tokens, return_aux_loss=True)
                a, am, ax = model(tokens[:, :-1], **kwargs)
                b, bm, bx = reference(tokens[:, :-1], **kwargs)
                torch.testing.assert_close(a, b)
                torch.testing.assert_close(ax, bx)
                for u, v in zip(am, bm):
                    torch.testing.assert_close(u, v)
                (a.square().mean() + sum(x.square().mean() for x in am) + .01*ax).backward()
                (b.square().mean() + sum(x.square().mean() for x in bm) + .01*bx).backward()
                for (name, u), (_, v) in zip(model.named_parameters(), reference.named_parameters()):
                    self.assertEqual(u.grad is None, v.grad is None, name)
                    if u.grad is not None:
                        torch.testing.assert_close(u.grad, v.grad)

    def test_moe_mtp_training_and_checkpointing(self):
        tokens = torch.randint(23, (2, 7))
        for checkpoint in (False, True):
            model = ModernGPT(**DIMS, use_moe=True, mtp_block_num=2,
                              n_kv_heads=2, tied_embedding=True,
                              num_selectable_experts=3, use_checkpoint=checkpoint)
            logits, mtp, aux = model(tokens[:, :-1], return_mtp=True,
                                    full_tokens=tokens, return_aux_loss=True)
            self.assertEqual([x.shape[1] for x in mtp], [5, 4])
            self.assertTrue(aux.requires_grad)
            loss = logits.square().mean() + model.mtp_weight * sum(x.square().mean() for x in mtp)
            (loss + model.moe_aux_weight * aux).backward()
            for block in [*model.blocks, *model.mtp_blocks]:
                self.assertIsNotNone(block.ffn.router.weight.grad)
                self.assertTrue(torch.isfinite(block.ffn.router.weight.grad).all())
            with self.assertRaises(NotImplementedError):
                model(tokens, use_cache=True, return_mtp=True)


if __name__ == '__main__':
    unittest.main()
