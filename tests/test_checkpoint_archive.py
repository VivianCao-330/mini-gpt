"""Destructive archival needs real serialization and failure-path verification."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import subprocess
import tempfile
import unittest
from unittest import mock
import torch
import engines.checkpoints as archive
import engines.checkpoints as run_and_archive


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(3, 2)
        self.register_buffer('bf16', torch.tensor([1, -0.0], dtype=torch.bfloat16))
    def forward(self, x):
        return self.linear(x) + self.bf16.float()


def factory(state):
    return Tiny(), (torch.ones(2, 3),), {}


class Archival(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
    def tearDown(self):
        self.tmp.cleanup()
    def run_fixture(self, name='one', status='completed', step=3, multiple=False):
        folder = self.root / name
        folder.mkdir(parents=True)
        model = Tiny()
        opt = torch.optim.AdamW(model.parameters())
        model(torch.ones(2, 3)).sum().backward(); opt.step()
        state = dict(model=model.state_dict(), optimizer=opt.state_dict(), step=step,
                     config={'steps': 3}, rng=torch.get_rng_state(), metadata={'seed': 4})
        if multiple:
            state['optimizers'] = {'muon': opt.state_dict(), 'adamw': opt.state_dict()}
            state['extra_optimizer'] = opt.state_dict()
        path = folder/'checkpoint_latest.pt'
        torch.save(state, path)
        result = {'status': status, 'config': {'steps': 3}, 'artifact_hashes': {path.name: archive.sha256(path)}}
        (folder/'result.json').write_text(json.dumps(result))
        (folder/'status.json').write_text(json.dumps({'status': status}))
        return path, state
    def call(self, n=1, factory_fn=factory):
        return archive.archive_completed(self.root, expected_runs=n, factory=factory_fn)
    def test_save_checkpoint_verifies_before_replacing_and_cleans_temporary(self):
        path, state = self.run_fixture()
        archive.save_checkpoint(path, state)
        archive._equal(state, archive._load(path))
        original = archive.sha256(path)
        save = torch.save

        def corrupt(value, stream):
            save(dict(value, step=2), stream)

        with mock.patch.object(archive.torch, 'save', side_effect=corrupt):
            with self.assertRaises(archive.ArchiveError):
                archive.save_checkpoint(path, state)
        self.assertEqual(archive.sha256(path), original)
        self.assertFalse(list(path.parent.glob('.*.tmp')))
        with mock.patch.object(archive.os, 'replace', side_effect=OSError('disk error')):
            with self.assertRaises(OSError):
                archive.save_checkpoint(path, dict(state, step=2))
        self.assertEqual(archive.sha256(path), original)
        self.assertFalse(list(path.parent.glob('.*.tmp')))

    def test_both_cli_modes_use_the_same_archive_workflow(self):
        path, _ = self.run_fixture()
        options = ['--results-root', str(self.root), '--expected-runs', '1',
                   '--factory', 'tests.test_checkpoint_archive:factory']
        managed = subprocess.run([sys.executable, '-m', 'engines.checkpoints', *options,
                                  '--', sys.executable, '-c', 'pass'], capture_output=True, text=True)
        self.assertEqual(managed.returncode, 0, managed.stderr)
        receipt = archive.verify_current_checkpoint(path)
        standalone = subprocess.run([sys.executable, '-m', 'engines.checkpoints', 'archive', *options],
                                     capture_output=True, text=True)
        self.assertEqual(standalone.returncode, 0, standalone.stderr)
        self.assertEqual(json.loads(standalone.stdout)['status'], 'completed')
        self.assertEqual(archive.verify_current_checkpoint(path)['sha256'], receipt['sha256'])

    def test_roundtrip_all_fields_buffers_multiple_optimizers_idempotence(self):
        path, original = self.run_fixture(multiple=True)
        result_before = (path.parent/'result.json').read_bytes()
        self.call()
        after = archive._load(path)
        self.assertFalse(archive._optimizer_keys(after))
        for key, value in original.items():
            if key not in {'optimizer', 'optimizers', 'extra_optimizer'}:
                archive._equal(value, after[key])
        receipt = archive.verify_current_checkpoint(path)
        self.assertTrue(receipt['fixed_input_output_bitwise_equal'])
        self.assertEqual((path.parent/'result.json').read_bytes(), result_before)
        with self.assertRaises(archive.ArchiveError): archive.require_resumable(after)
        (path.parent/'status.json').write_text(json.dumps({'status': 'completed_and_archived'}))
        h = archive.sha256(path); self.call(); self.assertEqual(archive.sha256(path), h)
    def test_best_and_intermediate_weights_are_preserved(self):
        path,state=self.run_fixture()
        best=dict(state);best['step']=2;best['model']=state['model'].copy()
        best['model']['linear.weight']=best['model']['linear.weight']+0.25
        bp=path.parent/'checkpoint_best.pt';torch.save(best,bp)
        middle=dict(state);middle['step']=1
        mp=path.parent/'checkpoint_step1.pt';torch.save(middle,mp)
        self.call()
        archive._equal(archive._load(bp)['model'],best['model'])
        archive._equal(archive._load(mp)['model'],middle['model'])
        self.assertNotIn('optimizer',archive._load(bp))
        self.assertNotIn('optimizer',archive._load(mp))

    def test_default_modern_factory(self):
        from models.gpt import ModernGPT
        cfg=dict(vocab_size=32,d_model=8,n_heads=2,d_ff=16,n_layers=1)
        model=ModernGPT(**cfg);opt=torch.optim.AdamW(model.parameters())
        model(torch.tensor([[1,2,3]])).sum().backward();opt.step()
        folder=self.root/'modern';folder.mkdir();path=folder/'checkpoint_latest.pt'
        torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),step=1,
                        config=dict(architecture='ModernGPT',model=cfg,steps=1)),path)
        (folder/'result.json').write_text(json.dumps({'status':'completed','config':{'steps':1}}))
        archive.archive_completed(self.root,expected_runs=1)
        archive.verify_current_checkpoint(path)
        archive._equal(archive._load(path)['model'],model.state_dict())

    def test_all_run_completion_gate(self):
        good, _ = self.run_fixture('a')
        self.run_fixture('b', status='failed')
        old = archive.sha256(good)
        with self.assertRaises(archive.ArchiveError): self.call(2)
        self.assertEqual(archive.sha256(good), old)
    def test_incomplete_step_and_missing_run_fail_closed(self):
        path, _ = self.run_fixture(step=2); h=archive.sha256(path)
        with self.assertRaises(archive.ArchiveError): self.call()
        with self.assertRaises(archive.ArchiveError): self.call(2)
        self.assertEqual(archive.sha256(path), h)

    def test_weights_only_final_must_reach_completed_step(self):
        path, state = self.run_fixture(step=2)
        del state['optimizer']
        torch.save(state, path)
        (path.parent/'result.json').write_text(json.dumps(dict(status='completed', config={'steps': 3})))
        before = archive.sha256(path)
        with self.assertRaisesRegex(archive.ArchiveError, 'final/latest step 2'):
            self.call()
        self.assertEqual(archive.sha256(path), before)
    def test_retention_exception_keeps_full_state(self):
        path, _ = self.run_fixture()
        (path.parent/'checkpoint_retention.json').write_text(json.dumps({'keep_full_state': True, 'reason': 'paired resume check', 'release_when': 'resume check retired'}))
        h=archive.sha256(path); report=self.call()
        self.assertEqual(archive.sha256(path), h)
        self.assertEqual(report['records'][0]['status'], 'retained_full_state')
    def test_linked_file_rejected(self):
        import os
        path, _ = self.run_fixture(); other=path.parent/'checkpoint_best.pt'
        os.link(path, other); h=archive.sha256(path)
        with self.assertRaises(archive.ArchiveError): self.call()
        self.assertEqual(archive.sha256(path), h)
    def test_export_corruption_preserves_original(self):
        path, _ = self.run_fixture(); h=archive.sha256(path); save=torch.save
        def corrupt(state, stream):
            changed=dict(state); changed['model']=state['model'].copy()
            changed['model']['linear.weight']=changed['model']['linear.weight']+1
            save(changed, stream)
        with mock.patch.object(archive.torch, 'save', side_effect=corrupt):
            with self.assertRaises(archive.ArchiveError): self.call()
        self.assertEqual(archive.sha256(path), h)
        self.assertFalse(list(path.parent.glob('*.archive.tmp')))
    def test_incompatible_model_retains_optimizer(self):
        path,_=self.run_fixture(); h=archive.sha256(path)
        def wrong(state): return torch.nn.Linear(9,9), (torch.ones(1,9),), {}
        with self.assertRaises(RuntimeError): self.call(factory_fn=wrong)
        self.assertEqual(archive.sha256(path), h)
    def test_identity_mismatch_never_converts(self):
        path,state=self.run_fixture(); state['step']=1; torch.save(state,path); h=archive.sha256(path)
        # Keep structural step valid but alter weight identity relative to completion manifest.
        state['step']=3; state['model']['linear.weight']+=1; torch.save(state,path); h=archive.sha256(path)
        with self.assertRaises(archive.ArchiveError): self.call()
        self.assertEqual(archive.sha256(path), h)
    def test_atomic_replace_failure_retries_without_losing_source(self):
        path,_=self.run_fixture(); h=archive.sha256(path); replace=archive.os.replace
        def fail(source,dest):
            if Path(dest).resolve()==path.resolve(): raise OSError('simulated disk error')
            return replace(source,dest)
        with mock.patch.object(archive.os,'replace',side_effect=fail):
            with self.assertRaises(OSError): self.call()
        self.assertEqual(archive.sha256(path),h)
        self.call(); archive.verify_current_checkpoint(path)
    def test_post_replace_crash_recovers_receipt(self):
        path,_=self.run_fixture(); write=archive._json_write
        def fail_after_replace(p,obj):
            if Path(p).name=='checkpoint_archives.json' and any(v['status']=='committed' for v in obj['files'].values()):
                raise OSError('simulated crash after checkpoint commit')
            return write(p,obj)
        with mock.patch.object(archive,'_json_write',side_effect=fail_after_replace):
            with self.assertRaises(OSError): self.call()
        self.call(); archive.verify_current_checkpoint(path)
    def test_changed_source_during_verification_not_overwritten(self):
        path, initial = self.run_fixture()
        def changed(state):
            tmp = path.with_suffix('.new')
            torch.save(dict(initial, step=2), tmp)
            tmp.replace(path)
            return factory(state)
        with self.assertRaises(archive.ArchiveError): self.call(factory_fn=changed)
        self.assertEqual(archive._load(path)['step'], 2)
        self.assertIn('optimizer', archive._load(path))
    def test_archive_tampering_detected(self):
        path,_=self.run_fixture(); self.call()
        with path.open('ab') as stream: stream.write(b'changed')
        with self.assertRaises(archive.ArchiveError): archive.verify_current_checkpoint(path)
    def test_training_failure_does_not_archive(self):
        path,_=self.run_fixture(); h=archive.sha256(path)
        code=run_and_archive.run([sys.executable,'-c','raise SystemExit(7)'],self.root,1,factory)
        self.assertEqual(code,7); self.assertEqual(archive.sha256(path),h)
        self.assertFalse((path.parent/'checkpoint_archives.json').exists())
    def test_wrapper_success_archives_automatically(self):
        path,_=self.run_fixture()
        code=run_and_archive.run([sys.executable,'-c','pass'],self.root,1,factory)
        self.assertEqual(code,0); archive.verify_current_checkpoint(path)
        self.assertEqual(json.loads((self.root/'managed_execution.json').read_text())['status'],'completed')
    def test_wrapper_archive_failure_is_nonzero(self):
        path,_=self.run_fixture(step=2);h=archive.sha256(path)
        code=run_and_archive.run([sys.executable,'-c','pass'],self.root,1,factory)
        self.assertEqual(code,1);self.assertEqual(archive.sha256(path),h)
        self.assertEqual(json.loads((self.root/'managed_execution.json').read_text())['status'],'archive_failed')
    def test_study_lock_blocks_duplicate_archiver(self):
        self.run_fixture()
        with archive.study_lock(self.root):
            with self.assertRaises(archive.ArchiveError): self.call()

    def test_save_checkpoint_unverified_mode_and_unknown_default_architecture(self):
        path, state = self.run_fixture()
        archive.save_checkpoint(path, state, verify=False)
        archive._equal(state, archive._load(path))
        with self.assertRaisesRegex(archive.ArchiveError, 'Unsupported default architecture'):
            archive.default_factory(dict(config=dict(architecture='unknown_arch')))


if __name__=='__main__': unittest.main()
