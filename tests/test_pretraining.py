import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch

from dataset.language_model_loader import TokenStream
from dataset.token_cache import ShardWriter, write_json
from pretraining.model import MODEL_408M, PretrainingGPT
from pretraining.optim import Optimizer
from pretraining import train
from pretraining.train import run
from pretraining.prepare import document_split


TINY = dict(vocab_size=257, d_model=16, n_heads=4, n_kv_heads=2,
            d_ff=24, expert_d_ff=12, n_layers=2, num_experts=4, top_k=2)


def corpus(path):
    writers = {s: ShardWriter(path, s, 67) for s in ('train', 'validation')}
    for i, writer in enumerate(writers.values()):
        writer.append([(n * (i + 1)) % 257 for n in range(600)])
        writer.flush()
    manifest = path / 'manifest.json'
    write_json(manifest, dict(status='completed', tokenizer=dict(vocab_size=257),
        splits={s:w.shards for s,w in writers.items()}))
    return manifest


class PretrainingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_selected_continuation_schedule(self):
        from pretraining.train import continuation_multiplier
        plan = dict(start_tokens=100, end_tokens=300, end_multiplier=.5)
        observed = [continuation_multiplier(t, plan) for t in (0, 100, 200, 300, 400)]
        self.assertEqual(observed, [1., 1., .75, .5, .5])
        with self.assertRaises(ValueError):
            continuation_multiplier(200, dict(plan, end_tokens=100))

    def test_parameter_count(self):
        with torch.device('meta'):
            model = PretrainingGPT(MODEL_408M)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 407998464)

    def test_sdpa_forward_backward_checkpoint_and_causality(self):
        torch.manual_seed(0)
        reference = PretrainingGPT(TINY, backend='manual')
        candidate = PretrainingGPT(TINY, backend='sdpa', activation_checkpointing=True)
        candidate.load_state_dict(reference.state_dict())
        x = torch.randint(257, (2, 8))
        for model in (reference, candidate):
            logits, aux = model(x, return_aux_loss=True)
            (logits.square().mean() + .01 * aux).backward()
        torch.testing.assert_close(reference(x), candidate(x), atol=1e-6, rtol=1e-5)
        for a, b in zip(reference.parameters(), candidate.parameters()):
            if a.grad is not None:
                torch.testing.assert_close(a.grad, b.grad, atol=1e-6, rtol=1e-4)
        changed = x.clone()
        changed[:, 4:] = (changed[:, 4:]+1) % 257
        torch.testing.assert_close(candidate(x)[:, :4], candidate(changed)[:, :4])

    def test_router_partition_and_restore(self):
        for kind in ('adamw', 'muon'):
            model = PretrainingGPT(TINY)
            optimizer = Optimizer(model, muon_lr=.01, aux_lr=.001, router_lr=.002,
                                  router_optimizer=kind)
            self.assertEqual(optimizer.partition['blocks.1.ffn.router.weight'], 'router_'+kind)
            (model(torch.ones(1,4,dtype=torch.long)).sum()).backward()
            optimizer.step()
            restored = Optimizer(model, muon_lr=.01, aux_lr=.001, router_lr=.002,
                                 router_optimizer=kind)
            restored.load_state_dict(optimizer.state_dict())
            self.assertEqual(len(restored.partition), len(list(model.parameters())))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_cuda_bf16_flash_forward_and_backward(self):
        torch.manual_seed(17)
        config = dict(TINY,d_model=128,n_heads=2,n_kv_heads=1,d_ff=192,expert_d_ff=96)
        manual = PretrainingGPT(config, backend='manual').cuda()
        flash = PretrainingGPT(config, backend='flash').cuda()
        flash.load_state_dict(manual.state_dict())
        x=torch.randint(257,(2,16),device='cuda')
        outputs=[]
        for model in (manual,flash):
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits,aux=model(x,return_aux_loss=True)
                loss=logits.float().square().mean()+.01*aux
            loss.backward()
            outputs.append(logits.float())
        torch.testing.assert_close(*outputs,atol=.025,rtol=.03)
        for a,b in zip(manual.parameters(),flash.parameters()):
            if a.grad is not None:
                torch.testing.assert_close(a.grad,b.grad,atol=.008,rtol=.05)

    def test_document_partitions_do_not_cross(self):
        by_text,by_url={},{}
        for i in range(1000):
            row=dict(text=f'content {i%250}',url=f'https://example.org/{i%199}')
            split,content=document_split(row)
            if split:
                by_text.setdefault(content,set()).add(split)
                by_url.setdefault(row['url'],set()).add(split)
        self.assertTrue(all(len(s)==1 for s in [*by_text.values(),*by_url.values()]))

    def test_mmap_crossing_and_sampler_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = corpus(Path(directory))
            stream = TokenStream(manifest, 'train', 16)
            self.assertEqual(stream.read(60,20).tolist(), list(range(60,80)))
            stream.batch(4)
            state = stream.state_dict()
            expected = stream.batch(5)
            new = TokenStream(manifest, 'train', 16)
            new.load_state_dict(state)
            for a,b in zip(expected,new.batch(5)):
                self.assertTrue(torch.equal(a,b))

    def test_full_resume_and_completed_archive(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = corpus(root / 'data')
            c = dict(model=TINY, target_tokens=70, context_length=8, batch_tokens=32,
                microbatch=2, eval_sequences=4, seed=42,
                backend='flash' if torch.cuda.is_available() else 'sdpa',
                bf16=torch.cuda.is_available(),
                device='cuda' if torch.cuda.is_available() else 'cpu',
                activation_checkpointing=True, muon_lr=.008, aux_lr=.001,
                router_lr=.001, router_optimizer='adamw', moe_aux_weight=.01,
                clip_norm=1., eval_interval=1, checkpoint_interval=1, warmup_tokens=32)
            run(c,manifest,root/'straight')
            def interrupt(path, state):
                if path.name == 'checkpoint_latest.pt' and state['step'] == 2:
                    raise InterruptedError('crash before checkpoint publication')
                save(path, state)

            save = train.atomic_checkpoint
            with patch.object(train, 'atomic_checkpoint', interrupt), self.assertRaises(InterruptedError):
                run(c,manifest,root/'resumed')
            metrics = root/'resumed/metrics.jsonl'
            self.assertEqual([json.loads(line)['step'] for line in metrics.read_text().splitlines()], [1, 2])
            run(c,manifest,root/'resumed',resume=True)
            self.assertEqual([json.loads(line)['step'] for line in metrics.read_text().splitlines()], [1, 2, 3])
            a=torch.load(root/'straight/checkpoint_latest.pt',weights_only=False)
            b=torch.load(root/'resumed/checkpoint_latest.pt',weights_only=False)
            self.assertEqual(a['tokens'],70)
            self.assertFalse(a['_archive']['resume_supported'])
            for key in a['model']:
                self.assertTrue(torch.equal(a['model'][key],b['model'][key]),key)
            self.assertTrue((root/'resumed/archive_summary.json').exists())
            evaluation = root/'resumed/eval'
            result = subprocess.run([sys.executable, '-m', 'evaluation.periodic',
                '--run-dir', str(root/'resumed'), '--manifest', str(manifest),
                '--interval-tokens', '32', '--once'], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            point = json.loads((evaluation/'points/step-00000003.json').read_text())
            self.assertEqual((point['snapshot_tokens'], point['targets']), (70, 599))


if __name__ == '__main__':
    unittest.main()
