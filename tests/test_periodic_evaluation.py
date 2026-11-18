import copy
import hashlib
import json
import tempfile
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from evaluation.periodic import (make_selection, next_threshold, slowdown,
                                       throughput, read_snapshot, evaluate, json_hash,
                                       compatible_config, checkpoint_source)


class PeriodicEvaluationTest(unittest.TestCase):
    def test_implementation_migration_cannot_change_selection_or_protocol(self):
        old=dict(selection_sha256='fixed', source_sha256={'model':'a'}, implementation_sha256={'periodic':'old'})
        new=dict(old, implementation_sha256={'periodic':'new'})
        migration=dict(previous_config_sha256=json_hash(old), selection_sha256='fixed',
            previous_implementation_sha256=old['implementation_sha256'],
            current_implementation_sha256=new['implementation_sha256'])
        self.assertEqual(compatible_config(old,new,migration),old)
        for bad in (dict(new,selection_sha256='other'), dict(new,source_sha256={'model':'b'}),
                    dict(new,implementation_sha256={'periodic':'unregistered'})):
            with self.assertRaises(ValueError): compatible_config(old,bad,migration)
        with self.assertRaises(ValueError): compatible_config(old,new,{})

    def test_lr_fork_requires_verified_selection_and_unchanged_model(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);output=root/'periodic';output.mkdir()
            code=root/'fork';(code/'pretraining').mkdir(parents=True)
            contents={'pretraining/model.py':'same model', 'pretraining/train.py':'lr only',
                      'pretraining/lr_comparison_schedule.py':'schedule'}
            hashes={}
            for name,content in contents.items():
                (code/name).write_text(content);hashes[name]=hashlib.sha256(content.encode()).hexdigest()
            original={'pretraining/model.py':hashes['pretraining/model.py'], 'pretraining/train.py':'old'}
            c=dict(model={'size':1},lr_comparison={'end_multiplier':.5})
            snapshot=dict(identity={'source_sha256':hashes},config=c,step=20)
            config=dict(source_sha256=original,selection_sha256='fixed')
            registry=dict(original_source_sha256=original,source_sha256=hashes,
                          config=c,selection_sha256='fixed',code=str(code))
            (output/'compatible_training_sources.json').write_text(json.dumps(registry))
            receipt_path=root/'lr-comparison-20261115/production_selection.json'
            receipt_path.parent.mkdir()
            with self.assertRaises(FileNotFoundError):checkpoint_source(output,snapshot,config,production_selection=receipt_path)
            receipt=dict(status='verified',selected_arm='cooldown',config=c,source_sha256=hashes,
                         selection_sha256='fixed',code=str(code),step=20,lr_multiplier_after_selection=.5)
            receipt_path.write_text(json.dumps(receipt))
            self.assertEqual(checkpoint_source(output,snapshot,config,production_selection=receipt_path)['selected_lr_arm'],'cooldown')
            receipt_path.write_text(json.dumps(dict(receipt,selected_arm='baseline')))
            with self.assertRaises(ValueError):checkpoint_source(output,snapshot,config,production_selection=receipt_path)
            receipt_path.write_text(json.dumps(receipt))
            (code/'pretraining/model.py').write_text('changed model')
            with self.assertRaises(ValueError):checkpoint_source(output,snapshot,config,production_selection=receipt_path)

    def test_fixed_selection_covers_inputs_and_targets(self):
        audit=dict(validation_tokens=14, manifest_sha256='data', documents=[
            dict(id=3, start=4, stop=5, exclude_from_screened_subset=True)])
        chosen=make_selection(audit, dict(context_length=4))
        self.assertEqual(chosen['screened_windows'], [2,3])
        self.assertEqual(chosen['screened_target_tokens'], 5)
        self.assertEqual(chosen['full_target_tokens'], 13)
        self.assertEqual(chosen, make_selection(copy.deepcopy(audit), dict(context_length=4)))
        self.assertNotEqual(json_hash(chosen), json_hash(dict(chosen, screened_windows=[3])))

    def test_milestones_use_actual_snapshot_tokens_and_finish(self):
        self.assertEqual(next_threshold([dict(snapshot_tokens=1_350_041_600)],500_000_000,6_000_000_000),1_500_000_000)
        self.assertEqual(next_threshold([dict(snapshot_tokens=2_060_000_000)],500_000_000,6_000_000_000),2_500_000_000)
        self.assertIsNone(next_threshold([dict(snapshot_tokens=6_000_000_000)],500_000_000,6_000_000_000))
        self.assertEqual(next_threshold([dict(snapshot_tokens=5_900_000_000)],700_000_000,6_000_000_000),6_000_000_000)

    def test_throughput_guard_and_recovery_hysteresis(self):
        self.assertTrue(slowdown(25000,22000))
        self.assertFalse(slowdown(25000,23000))
        self.assertTrue(slowdown(25000,23000,paused=True))
        self.assertFalse(slowdown(25000,24000,paused=True))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'metrics.jsonl'
            p.write_text('\n'.join(json.dumps(dict(tokens_per_second=x,update_seconds=1)) for x in [23000,25000,24000])+'\n{"partial":')
            self.assertEqual(throughput(p),24000)

    @unittest.skipUnless(sys.platform.startswith('linux'), 'Pinned /proc file descriptor is Linux-only')
    def test_ram_snapshot_survives_atomic_checkpoint_replacement(self):
        import torch
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'checkpoint.pt'; next_path=Path(d)/'next.pt'
            original=dict(model={'w':torch.arange(20.)}, config={}, identity={},step=7,tokens=100,
                          optimizer={'large':torch.ones(100)})
            torch.save(original,p); expected=hashlib.sha256(p.read_bytes()).hexdigest()
            torch.save(dict(original, step=8,tokens=200),next_path)
            load=torch.load
            def replace_after_load(*args,**kwargs):
                loaded=load(*args,**kwargs); next_path.replace(p);return loaded
            with patch('torch.load',side_effect=replace_after_load):
                actual=read_snapshot(p)
            self.assertEqual(actual['step'],7)
            self.assertEqual(actual['checkpoint_sha256'],expected)
            self.assertNotIn('optimizer',actual)
            self.assertEqual(actual['retained_checkpoint_bytes'],0)
            torch.testing.assert_close(actual['model']['w'],original['model']['w'])
            self.assertEqual(torch.load(p,weights_only=False)['step'],8)

    def test_cpu_evaluation_scores_every_target_without_parameter_updates(self):
        import torch
        import numpy as np
        from pretraining.model import PretrainingGPT
        from dataset.token_cache import ShardWriter, write_json
        torch.set_num_threads(1)
        torch.manual_seed(19)
        c=dict(vocab_size=257,d_model=16,n_heads=4,n_kv_heads=2,d_ff=24,
               expert_d_ff=12,n_layers=2,num_experts=4,top_k=2)
        model=PretrainingGPT(c,backend='sdpa',moe_backend='expert_batched').eval()
        state={k:v.detach().clone() for k,v in model.state_dict().items()}
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); out=root/'eval';out.mkdir();data=root/'data/tokens'
            writer=ShardWriter(data,'validation',shard_tokens=17)
            values=np.arange(42);writer.append(values);writer.flush()
            manifest=data/'manifest.json'
            write_json(manifest,dict(status='completed',splits={'validation':writer.shards}))
            data_hash=hashlib.sha256(manifest.read_bytes()).hexdigest()
            run=root/'study/pretrain_6b';run.mkdir(parents=True)
            write_json(run/'status.json',dict(status='completed'))
            (run/'metrics.jsonl').write_text(json.dumps(dict(tokens_per_second=25000,update_seconds=1)))
            audit=dict(validation_tokens=42,manifest_sha256=data_hash,documents=[
                dict(id=1,start=8,stop=9,exclude_from_screened_subset=True)])
            selection=make_selection(audit,dict(context_length=8))
            config=dict(source_sha256={},legacy_seed=123456,legacy_sequences=2,
                        selection_sha256=json_hash(selection),dtype='bf16_autocast')
            snapshot=dict(config=dict(model=c,context_length=8,moe_backend='expert_batched'),
                identity=dict(source_sha256={},data_sha256=data_hash),step=5,tokens=500,
                checkpoint_sha256='fixture',snapshot_method='fixture',model=copy.deepcopy(state))
            with patch('evaluation.periodic.read_snapshot',return_value=snapshot):
                result=evaluate(out,Path(__file__).resolve().parents[1],config,selection,500,25000,
                                run_dir=run, manifest=manifest)
            self.assertEqual(result['full_validation']['tokens'],41)
            self.assertEqual(result['screened_clean_context_windows']['tokens'],25)
            # Independently concatenate per-token losses, including the one-token final window.
            losses=[]
            with torch.inference_mode(),torch.autocast('cpu',dtype=torch.bfloat16):
                for offset in range(0,41,8):
                    end=min(offset+8,41)
                    logits=model(torch.tensor(values[offset:end]).view(1,-1))
                    loss=torch.nn.functional.cross_entropy(logits.float().flatten(0,1),torch.tensor(values[offset+1:end+1]),reduction='none')
                    losses.extend(loss.double().tolist())
            self.assertAlmostEqual(result['full_validation']['ce'],sum(losses)/41,places=6)
            self.assertAlmostEqual(result['screened_clean_context_windows']['ce'],sum(losses[16:])/25,places=6)
            for key,value in model.state_dict().items():
                torch.testing.assert_close(value,state[key],rtol=0,atol=0)


if __name__=='__main__':unittest.main()
