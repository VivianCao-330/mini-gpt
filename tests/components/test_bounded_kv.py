import unittest
import torch
from models.gpt import GPT


class BoundedKvTest(unittest.TestCase):
    def test_bounded_kv(self):
        def make_model(window):
            return GPT(
                vocab_size=513,
                d_model=32,
                n_heads=4,
                n_kv_heads=2,
                d_ff=128,
                n_layers=2,
                sliding_window=window
            )


        @torch.inference_mode()
        def test_window(window):
            torch.manual_seed(42)

            model = make_model(window)
            model.eval()

            tokens = torch.randint(0, 513, (1, 15))

            # Reference: all tokens processed together.
            full_logits = model(tokens)

            # Prefill the first 5 positions.
            first_logits, cache = model(
                tokens[:, :5],
                use_cache=True
            )

            assert torch.allclose(
                first_logits,
                full_logits[:, :5],
                atol=1e-5,
                rtol=1e-5
            )

            # Decode the remaining positions one at a time.
            for pos in range(5, tokens.shape[1]):
                step_logits, cache = model(
                    tokens[:, pos:pos + 1],
                    past_key_values=cache,
                    use_cache=True
                )

                assert torch.allclose(
                    step_logits,
                    full_logits[:, pos:pos + 1],
                    atol=1e-5,
                    rtol=1e-5
                ), f"Mismatch at position {pos}"

                for layer_cache in cache:
                    K = layer_cache["k"]
                    V = layer_cache["v"]

                    expected_len = min(window - 1, pos + 1)

                    assert K.shape == (1, 2, expected_len, 8)
                    assert V.shape == (1, 2, expected_len, 8)

                    assert layer_cache["next_position"] == pos + 1

                    assert (
                        layer_cache["start_position"]
                        + K.shape[2]
                        == layer_cache["next_position"]
                    )

            print(f"Window {window}: passed")


        test_window(1)
        test_window(3)
        test_window(5)
        test_window(16)

        @torch.inference_mode()
        def test_chunks():
            torch.manual_seed(42)

            model = make_model(window=3)
            model.eval()

            tokens = torch.randint(0, 513, (1, 15))
            reference = model(tokens)

            cache = None
            outputs = []

            for start, end in [(0, 4), (4, 9), (9, 15)]:
                logits, cache = model(
                    tokens[:, start:end],
                    past_key_values=cache,
                    use_cache=True
                )
                outputs.append(logits)

            combined = torch.cat(outputs, dim=1)

            assert torch.allclose(
                combined, reference,
                atol=1e-5,
                rtol=1e-5
            )

            print("Chunked KV-cache test passed!")


        test_chunks()
