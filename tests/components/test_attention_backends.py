"""Manual/SDPA equivalence, cache masks and the learner-owned Triton hook."""
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

import kernels.triton_attention as triton_attention_module
from kernels.attention import attention as attention_core
from models.gpt import CausalSelfAttention, GPT


class AttentionBackendTests(unittest.TestCase):
    def setUp(self):
        self.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        torch.manual_seed(11)

    def tearDown(self):
        torch.set_num_threads(self.threads)

    def test_outputs_input_and_parameter_gradients_match(self):
        for window in (None, 1, 4):
            for kv_heads in (2, 4):
                with self.subTest(window=window, kv_heads=kv_heads):
                    options = dict(d_model=32, n_heads=4, n_kv_heads=kv_heads,
                                   qk_norm=True, sliding_window=window)
                    manual = CausalSelfAttention(**options)
                    sdpa = CausalSelfAttention(**options, attention_backend="sdpa")
                    sdpa.load_state_dict(manual.state_dict(), strict=True)
                    x = torch.randn(2, 7, 32, requires_grad=True)
                    y = x.detach().clone().requires_grad_(True)
                    expected, actual = manual(x), sdpa(y)
                    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
                    upstream = torch.randn_like(expected)
                    expected.backward(upstream)
                    actual.backward(upstream)
                    torch.testing.assert_close(y.grad, x.grad, rtol=3e-5, atol=3e-6)
                    for (name, p), (_, q) in zip(manual.named_parameters(), sdpa.named_parameters()):
                        self.assertIsNotNone(p.grad, name)
                        torch.testing.assert_close(q.grad, p.grad, rtol=5e-5, atol=5e-6,
                                                   msg=lambda message: name + ": " + message)

    @torch.no_grad()
    def test_cached_chunks_and_eviction_match_full_manual_attention(self):
        for window in (None, 1, 4):
            with self.subTest(window=window):
                options = dict(vocab_size=32, d_model=32, n_heads=4, n_kv_heads=2,
                               d_ff=64, n_layers=2, sliding_window=window)
                reference = GPT(**options).eval()
                sdpa = GPT(**options, attention_backend="sdpa").eval()
                sdpa.load_state_dict(reference.state_dict(), strict=True)
                tokens = torch.randint(0, 32, (2, 11))
                expected = reference(tokens)
                cache, start = None, 0
                for length in (3, 2, 1, 5):
                    actual, cache = sdpa(tokens[:, start:start+length],
                                         past_key_values=cache, use_cache=True)
                    torch.testing.assert_close(actual, expected[:, start:start+length],
                                               rtol=2e-5, atol=2e-6)
                    start += length
                    for layer in cache:
                        self.assertEqual(layer["next_position"], start)
                        self.assertEqual(layer["k"].shape[1], 2)
                        self.assertEqual(layer["k"].shape[2], start if window is None
                                         else min(start, window-1))

    def test_sdpa_uses_causal_fast_path_then_offset_mask(self):
        attention = CausalSelfAttention(16, 2, attention_backend="sdpa")
        original = F.scaled_dot_product_attention
        with patch.object(F, "scaled_dot_product_attention", wraps=original) as sdpa:
            _, cache = attention(torch.randn(1, 3, 16), use_cache=True)
            self.assertTrue(sdpa.call_args.kwargs["is_causal"])
            self.assertIsNone(sdpa.call_args.kwargs["attn_mask"])
            attention(torch.randn(1, 2, 16), past_kv=cache, use_cache=True)
            self.assertFalse(sdpa.call_args.kwargs["is_causal"])
            expected = torch.tensor([[True, True, True, True, False],
                                     [True, True, True, True, True]])
            torch.testing.assert_close(sdpa.call_args.kwargs["attn_mask"], expected)
            self.assertEqual(sdpa.call_args.kwargs["dropout_p"], 0.0)

    def test_backend_reaches_mtp_blocks_and_checkpoint_parameters_are_compatible(self):
        options = dict(vocab_size=32, d_model=16, n_heads=2, d_ff=32,
                       n_layers=1, mtp_block_num=1, use_moe=True,
                       num_selectable_experts=2, top_k=1)
        manual = GPT(**options)
        sdpa = GPT(**options, attention_backend="sdpa")
        sdpa.load_state_dict(manual.state_dict(), strict=True)
        for block in (*sdpa.blocks, *sdpa.mtp_blocks):
            self.assertEqual(block.attention.attention_backend, "sdpa")
        self.assertEqual(list(dict(manual.named_parameters())), list(dict(sdpa.named_parameters())))
        tokens = torch.randint(0, 32, (1, 6))
        expected, expected_mtp = manual(tokens[:, :-1], full_tokens=tokens, return_mtp=True)
        actual, actual_mtp = sdpa(tokens[:, :-1], full_tokens=tokens, return_mtp=True)
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
        torch.testing.assert_close(actual_mtp, expected_mtp, rtol=2e-5, atol=2e-6)

    def test_unknown_backend_and_unimplemented_triton_do_not_fall_back(self):
        with self.assertRaisesRegex(ValueError, "attention_backend"):
            CausalSelfAttention(16, 2, attention_backend="typo")
        attention = CausalSelfAttention(16, 2, attention_backend="triton")
        with patch.object(F, "scaled_dot_product_attention") as sdpa:
            with self.assertRaisesRegex(NotImplementedError, "kernels.triton_attention"):
                attention(torch.randn(1, 3, 16))
            sdpa.assert_not_called()

    def test_is_causal_and_attn_mask_are_mutually_exclusive(self):
        q = torch.randn(1, 2, 4, 8)
        k = torch.randn(1, 2, 4, 8)
        v = torch.randn(1, 2, 4, 8)
        mask = torch.ones(4, 4, dtype=torch.bool)
        for backend in ("manual", "sdpa", "triton"):
            with self.subTest(backend=backend):
                with self.assertRaisesRegex(ValueError, "is_causal"):
                    attention_core(q, k, v, backend=backend, attn_mask=mask, is_causal=True)

    def test_triton_backend_expands_gqa_kv_heads_before_dispatch(self):
        q = torch.randn(1, 4, 3, 8)
        k = torch.randn(1, 2, 3, 8)
        v = torch.randn(1, 2, 3, 8)
        captured = {}

        def fake_triton(q_arg, k_arg, v_arg, *, attn_mask=None, is_causal=False):
            captured["shapes"] = (q_arg.shape, k_arg.shape, v_arg.shape)
            captured["is_causal"] = is_causal
            return torch.zeros_like(q_arg)

        with patch.object(triton_attention_module, "attention", side_effect=fake_triton):
            out = attention_core(q, k, v, backend="triton", is_causal=True, enable_gqa=True)
        self.assertEqual(out.shape, q.shape)
        self.assertEqual(captured["shapes"], ((1, 4, 3, 8), (1, 4, 3, 8), (1, 4, 3, 8)))
        self.assertTrue(captured["is_causal"])


if __name__ == "__main__":
    unittest.main()
