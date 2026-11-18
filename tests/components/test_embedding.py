import unittest
import torch
from models.gpt import GPT


class EmbeddingTest(unittest.TestCase):
    def test_embedding(self):
        def make_model(tied_embedding):
            return GPT(
                vocab_size=513,
                d_model=32,
                n_heads=4,
                d_ff=128,
                n_layers=2,
                tied_embedding=tied_embedding
            )


        untied = make_model(False)
        tied = make_model(True)

        # Test 1: Are the parameters actually shared?
        assert tied.embedding.weight is tied.lm_head.weight
        assert untied.embedding.weight is not untied.lm_head.weight

        # Test 2: Does tying reduce parameter count?
        count_untied = sum(p.numel() for p in untied.parameters())
        count_tied = sum(p.numel() for p in tied.parameters())

        assert count_untied - count_tied == 513 * 32

        # Test 3: Does the tied model support forward/backward?
        inputs = torch.randint(0, 513, (2, 8))
        targets = torch.randint(0, 513, (2, 8))

        logits = tied(inputs)

        assert logits.shape == (2, 8, 513)

        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, 513),
            targets.reshape(-1)
        )

        loss.backward()

        assert tied.embedding.weight.grad is not None
        assert torch.isfinite(tied.embedding.weight.grad).all()
