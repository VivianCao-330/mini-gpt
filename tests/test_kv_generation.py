import unittest
import torch
from models.gpt import GPT
from inference.generate import generate_cached


class KvGenerationTest(unittest.TestCase):
    def test_kv_generation(self):
        @torch.inference_mode()
        def generate_uncached_greedy(
            model, prompt_ids, max_new_tokens
        ):
            model.eval()
            generated = prompt_ids.clone()

            for _ in range(max_new_tokens):
                logits = model(generated)

                next_token = torch.argmax(
                    logits[:, -1, :],
                    dim=-1,
                    keepdim=True
                )

                generated = torch.cat(
                    [generated, next_token],
                    dim=1
                )

            return generated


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

        prompt = torch.tensor([[10, 20, 30, 40]])

        uncached = generate_uncached_greedy(
            model, prompt, max_new_tokens=12
        )

        cached = generate_cached(
            model, prompt, max_new_tokens=12, temperature=0
        )


        assert torch.equal(uncached, cached)
        assert cached.shape == (1, 16)

        class AlwaysEOS(torch.nn.Module):
            def eval(self):
                return self

            def forward(
                self, token_ids,
                past_key_values=None,
                use_cache=False
            ):
                B, T = token_ids.shape

                logits = torch.zeros(B, T, 10)
                logits[..., 9] = 100.0

                return logits, []


        prompt = torch.tensor([[1, 2, 3]])

        output = generate_cached(
            AlwaysEOS(),
            prompt,
            max_new_tokens=20,
            eos_id=9,
            temperature=0,
        )

        assert output.tolist() == [[1, 2, 3, 9]]
