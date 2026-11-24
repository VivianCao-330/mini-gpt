"""Architecture identity, vocabulary and full-target evaluation checks."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path
import unittest
import torch
import torch.nn.functional as F
from inference.generate import load_model
from evaluation.final import evaluate
from models.gpt import GPT
from models.gpt import ModernGPT
from pretraining.model import PretrainingGPT
from dataset.language_model_loader import TokenStream
from dataset.token_cache import ShardWriter, digest, write_json


class ModelLoadingTests(unittest.TestCase):
    def test_research_component_options_stay_in_research_factory(self):
        from models.frequency_rope import make_legacy_rope_model
        config = dict(vocab_size=23, d_model=16, n_heads=4, d_ff=24, n_layers=2,
                      qk_norm=True, norm_type='layer', norm_bias=True,
                      attention_bias=True, head_bias=True, learnable_rope=True)
        model = make_legacy_rope_model(config).eval()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'research.pt'
            torch.save(dict(config=config, model=model.state_dict()), path)
            restored, _, _, _ = load_model(path, architecture='research')
            tokens = torch.tensor([[1, 2, 3, 4]])
            torch.testing.assert_close(restored(tokens), model(tokens), rtol=0, atol=0)

    def test_architectures_roundtrip_and_ambiguous_config_rejected(self):
        c = dict(vocab_size=257, d_model=16, n_heads=4, d_ff=24, n_layers=2)
        pre = dict(c, n_kv_heads=2, expert_d_ff=12, num_experts=4, top_k=2)
        with tempfile.TemporaryDirectory() as d:
            for name, model, config in [('gpt', GPT(**c), c), ('modern', ModernGPT(**c), c),
                    ('pretraining', PretrainingGPT(pre), dict(model=pre, context_length=8))]:
                path = Path(d)/f'{name}.pt'
                torch.save(dict(config=config, model=model.state_dict()), path)
                restored, _, size, _ = load_model(path, architecture=name)
                tokens = torch.arange(8).view(1,-1)
                torch.testing.assert_close(restored(tokens), model.eval()(tokens), rtol=0, atol=0)
                self.assertEqual(size, 257)
                if name != 'pretraining':
                    with self.assertRaisesRegex(ValueError, 'architecture'):
                        load_model(path)
                else:
                    self.assertEqual(load_model(path)[3], 'pretraining')

    def test_sampling_cli_supports_each_architecture_and_explicit_tokenizer(self):
        from tokenization.tokenizer import save_tokenizer
        c = dict(vocab_size=257, d_model=16, n_heads=4, d_ff=24, n_layers=2)
        pre = dict(c, n_kv_heads=2, expert_d_ff=12, num_experts=4, top_k=2)
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'weights.pt'
            tokenizer = Path(d)/'merges.pkl'
            save_tokenizer({}, tokenizer)
            for name, model, config in [('gpt', GPT(**c), c), ('modern', ModernGPT(**c), c),
                    ('pretraining', PretrainingGPT(pre), dict(model=pre, context_length=8))]:
                torch.save(dict(config=config, model=model.state_dict()), path)
                result = subprocess.run([sys.executable, '-m', 'inference.generate',
                    '--checkpoint', str(path), '--architecture', name,
                    '--tokenizer', str(tokenizer), '--prompt', 'a', '--max-new-tokens', '1',
                    '--temperature', '0'], check=True, capture_output=True, text=True)
                self.assertTrue(result.stdout.startswith('a'))

    def test_final_evaluation_counts_short_tail_and_preserves_weights(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            writer = ShardWriter(root, 'test', 7)
            writer.append(list(range(18))); writer.flush()
            manifest = root/'manifest.json'
            write_json(manifest, dict(status='completed', splits=dict(test=writer.shards)))
            stream = TokenStream(manifest, 'test', 8)
            model = GPT(257,16,4,24,1).eval()
            before = {k:v.clone() for k,v in model.state_dict().items()}
            result = evaluate(model, stream, 8)
            self.assertEqual(result['targets'],17)
            expected = 0.
            for start in (0,8,16):
                ids = torch.arange(start, min(start+9,18))
                expected += F.cross_entropy(model(ids[:-1].view(1,-1)).flatten(0,1), ids[1:], reduction='sum').item()
            self.assertAlmostEqual(result['cross_entropy'], expected/17)
            for k,v in model.state_dict().items():
                torch.testing.assert_close(v,before[k],rtol=0,atol=0)

    def test_cli_binds_equal_size_tokenizers_and_scores_short_split(self):
        from tokenization.tokenizer import save_tokenizer
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            correct, wrong = root/'correct.pkl', root/'wrong.pkl'
            save_tokenizer({(97, 98): 256}, correct)
            save_tokenizer({(99, 100): 256}, wrong)
            config = dict(vocab_size=258, d_model=8, n_heads=2, d_ff=16, n_layers=1)
            path = root/'model.pt'
            torch.save(dict(model=GPT(**config).state_dict(), config=dict(config, context_length=8),
                            identity=dict(tokenizer_sha256=digest(correct))), path)
            inference = subprocess.run([sys.executable, '-m', 'inference.generate',
                '--architecture', 'gpt', '--checkpoint', str(path), '--tokenizer', str(wrong)],
                capture_output=True, text=True)
            self.assertNotEqual(inference.returncode, 0)
            self.assertIn('Tokenizer SHA-256 mismatch', inference.stderr)

            writer = ShardWriter(root, 'test')
            writer.append([1, 2, 3, 4, 5]); writer.flush()
            manifest, output = root/'manifest.json', root/'output.json'
            command = [sys.executable, '-m', 'evaluation.final', '--architecture', 'gpt',
                       '--checkpoint', str(path), '--manifest', str(manifest),
                       '--split', 'test', '--output', str(output)]
            for tokenizer in (wrong, correct):
                write_json(manifest, dict(status='completed', splits=dict(test=writer.shards),
                    tokenizer=dict(vocab_size=258, merges_sha256=digest(tokenizer))))
                result = subprocess.run(command, capture_output=True, text=True)
                if tokenizer == wrong:
                    self.assertIn('Tokenizer SHA-256 mismatch', result.stderr)
                    self.assertFalse(output.exists())
                else:
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(json.loads(output.read_text())['targets'], 4)

    def test_gpt_config_validation_and_from_config_roundtrip(self):
        from models.config import GPTConfig

        cfg = GPTConfig(
            vocab_size=32, d_model=16, n_heads=4, d_ff=32, n_layers=2,
            activation='swiglu', qk_norm=True, n_kv_heads=2, use_moe=True,
            num_selectable_experts=4, num_shared_experts=1, top_k=2,
        )
        self.assertEqual(GPTConfig.from_dict(cfg.to_dict(), strict=True), cfg)
        torch.manual_seed(0)
        from_cfg = GPT.from_config(cfg)
        torch.manual_seed(0)
        direct = GPT(**cfg.to_dict())
        tokens = torch.tensor([[1, 2, 3, 4]])
        torch.testing.assert_close(from_cfg(tokens), direct(tokens), rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, 'Unknown GPTConfig'):
            GPTConfig.from_dict(dict(cfg.to_dict(), bogus=1), strict=True)
        with self.assertRaisesRegex(ValueError, 'divisible'):
            GPTConfig(vocab_size=32, d_model=15, n_heads=4, d_ff=32, n_layers=1)
