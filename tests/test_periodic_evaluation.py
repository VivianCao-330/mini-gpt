"""Unit tests for periodic CPU validation monitoring and RAM checkpoint snapshots."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from dataset.token_cache import ShardWriter, write_json
from evaluation.periodic import monitor_validation, read_snapshot
from pretraining.model import PretrainingGPT


class PeriodicEvaluationTest(unittest.TestCase):
    @unittest.skipUnless(sys.platform.startswith('linux'), 'Pinned /proc file descriptor is Linux-only')
    def test_ram_snapshot_survives_atomic_checkpoint_replacement(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'checkpoint.pt'
            next_path = Path(d) / 'next.pt'
            original = dict(
                model={'w': torch.arange(20.0)},
                config={},
                identity={},
                step=7,
                tokens=100,
                optimizer={'large': torch.ones(100)},
            )
            torch.save(original, p)
            expected = hashlib.sha256(p.read_bytes()).hexdigest()
            torch.save(dict(original, step=8, tokens=200), next_path)
            load = torch.load

            def replace_after_load(*args, **kwargs):
                loaded = load(*args, **kwargs)
                next_path.replace(p)
                return loaded

            with patch('torch.load', side_effect=replace_after_load):
                actual = read_snapshot(p)
            self.assertEqual(actual['step'], 7)
            self.assertEqual(actual['checkpoint_sha256'], expected)
            self.assertNotIn('optimizer', actual)
            self.assertEqual(actual['retained_checkpoint_bytes'], 0)
            torch.testing.assert_close(actual['model']['w'], original['model']['w'])
            self.assertEqual(torch.load(p, weights_only=False)['step'], 8)

    def test_monitor_validation_scores_published_checkpoint_and_rejects_mismatch(self):
        torch.set_num_threads(1)
        torch.manual_seed(19)
        model_cfg = dict(
            vocab_size=257, d_model=16, n_heads=4, n_kv_heads=2,
            d_ff=24, expert_d_ff=12, n_layers=2, num_experts=4, top_k=2,
        )
        model = PretrainingGPT(model_cfg, backend='sdpa', moe_backend='expert_batched').eval()
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            data = root / 'data'
            writer = ShardWriter(data, 'validation', shard_tokens=17)
            writer.append(np.arange(42))
            writer.flush()
            manifest = data / 'manifest.json'
            write_json(manifest, dict(status='completed', splits={'validation': writer.shards}))
            data_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()

            run_dir = root / 'run'
            run_dir.mkdir()
            config = dict(
                model=model_cfg,
                context_length=8,
                target_tokens=64,
                moe_backend='expert_batched',
            )
            identity = dict(data_sha256=data_hash, source_sha256={})
            write_json(run_dir / 'manifest.json', dict(status='running', config=config, identity=identity))
            write_json(run_dir / 'status.json', dict(status='completed', step=4, tokens=64))
            torch.save(
                dict(model=model.state_dict(), config=config, identity=identity, step=4, tokens=64),
                run_dir / 'checkpoint_latest.pt',
            )

            output = run_dir / 'eval'
            output.mkdir()
            args = SimpleNamespace(
                run_dir=run_dir,
                manifest=manifest,
                output=output,
                interval_tokens=32,
                target_tokens=None,
                once=True,
            )
            with contextlib.redirect_stdout(io.StringIO()):
                monitor_validation(args)
            point = json.loads((output / 'points' / 'step-00000004.json').read_text())
            self.assertEqual((point['snapshot_step'], point['snapshot_tokens'], point['targets']), (4, 64, 41))

            # Protocol changes must fail closed on an existing output directory.
            args.interval_tokens = 16
            with self.assertRaisesRegex(ValueError, 'protocol differs'):
                monitor_validation(args)


if __name__ == '__main__':
    unittest.main()
