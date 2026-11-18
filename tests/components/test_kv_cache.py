import unittest
import torch
from models.gpt import GPT


class KvCacheTest(unittest.TestCase):
    def test_kv_cache(self):
        T = 2
        past_len = 3
        key_len = past_len + T

        query_positions = torch.arange(T) + past_len
        key_positions = torch.arange(key_len)

        distance = (
            query_positions[:, None]
            - key_positions[None, :]
        )

        blocked = distance < 0

        expected = torch.tensor([
            [False, False, False, False, True],
            [False, False, False, False, False]
        ])

        assert torch.equal(blocked, expected)
        assert blocked.shape == (2, 5)

        blocked_local = (
            (distance < 0)
            | (distance >= 3)
        )

        expected_local = torch.tensor([
            [True, False, False, False, True],
            [True, True, False, False, False]
        ])

        assert torch.equal(blocked_local, expected_local)


        torch.manual_seed(42)

        model = GPT(
            vocab_size=513,
            d_model=32,
            n_heads=4,
            n_kv_heads=2,
            d_ff=128,
            n_layers=2,
            sliding_window=None
        )

        model.eval()

        tokens = torch.tensor([[10, 20, 30, 40, 50]])

        with torch.no_grad():
            full_logits = model(tokens)

            # Prefill: process the first three tokens.
            _, cache = model(
                tokens[:, :3],
                use_cache=True
            )

            # Process token 4.
            _, cache = model(
                tokens[:, 3:4],
                past_key_values=cache,
                use_cache=True
            )

            # Process token 5.
            cached_logits, cache = model(
                tokens[:, 4:5],
                past_key_values=cache,
                use_cache=True
            )

        assert torch.allclose(
            full_logits[:, -1, :],
            cached_logits[:, -1, :],
            atol=1e-5,
            rtol=1e-5
        )

        for layer in cache:
            K, V = layer['k'], layer['v']
            assert K.shape == (1, 2, 5, 8)
            assert V.shape == (1, 2, 5, 8)



        torch.manual_seed(42)

        model = GPT(
            vocab_size=513,
            d_model=32,
            n_heads=4,
            n_kv_heads=2,
            d_ff=128,
            n_layers=2,
            sliding_window=2
        )

        model.eval()

        tokens = torch.tensor([[10, 20, 30, 40, 50]])

        with torch.no_grad():
            full_logits = model(tokens)

            # Prefill: process the first three tokens.
            _, cache = model(
                tokens[:, :3],
                use_cache=True
            )

            # Process token 4.
            _, cache = model(
                tokens[:, 3:4],
                past_key_values=cache,
                use_cache=True
            )

            # Process token 5.
            cached_logits, cache = model(
                tokens[:, 4:5],
                past_key_values=cache,
                use_cache=True
            )

        assert torch.allclose(
            full_logits[:, -1, :],
            cached_logits[:, -1, :],
            atol=1e-5,
            rtol=1e-5
        )

        for layer in cache:
            K, V = layer['k'], layer['v']
            assert K.shape == (1, 2, 1, 8)
            assert V.shape == (1, 2, 1, 8)
