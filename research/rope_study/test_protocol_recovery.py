"""Recovery must reuse completed trials and preserve interrupted artifacts."""
import json,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import run_protocol as driver

class RecoveryTests(unittest.TestCase):
 def test_resume_preserves_checkpoint_and_skips_completed_trial(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);out=root/'execution';out.mkdir();corpus=root/'corpus';corpus.mkdir()
   manifest=corpus/'manifest.json';manifest.write_text('{"status":"completed"}')
   method=dict(id='fixed',initialization='standard',sharing='global',parameterization='direct',frozen=True)
   plan=root/'plan.json';plan.write_text(json.dumps(dict(implementation_sha256={},primary_methods=[method],exploratory_factorial=[])))
   entries=[]
   for lr,complete in [(.0001,True),(.0003,False)]:
    folder=out/'primary_lr_screen'/f'fixed_seed42_lr{lr:g}';folder.mkdir(parents=True)
    (folder/'status.json').write_text(json.dumps(dict(status='completed' if complete else 'running',step=5000 if complete else 250)))
    (folder/'checkpoint_latest.pt').write_bytes(b'preserve interrupted checkpoint')
    command=[sys.executable,str(root/'train_study.py'),'--corpus',str(corpus),'--output',str(folder),'--seed','42','--lr',str(lr),'--steps','5000','--warmup','1000','--device','mps',*driver.flags(method)]
    entries.append(dict(stage='primary_lr_screen',method='fixed',seed=42,lr=lr,steps=5000,output=str(folder),status='completed' if complete else 'running',command=command,pid=99999999,score=1.0 if complete else None))
   record=out/'execution.json';record.write_text(json.dumps(dict(status='running',driver_pid=99999998,protocol_sha256=driver.sha(plan),corpus_manifest_sha256=driver.sha(manifest),runs=entries)))
   class StopBeforeTraining(Exception):pass
   locks=[];real_flock=driver.fcntl.flock
   def remember_lock(handle,mode):
    locks.append(handle);return real_flock(handle,mode)
   with patch.object(driver,'ROOT',root),patch.object(driver,'PLAN',plan),patch.object(driver,'ACTIVE_RECORD',None),patch.object(driver.os,'kill',side_effect=ProcessLookupError),patch.object(driver.fcntl,'flock',side_effect=remember_lock),patch.object(sys,'argv',['run_protocol.py','--corpus',str(corpus),'--output',str(out),'--resume']),patch.object(driver.subprocess,'Popen',side_effect=StopBeforeTraining) as spawn:
    with self.assertRaises(StopBeforeTraining):driver.main()
   for handle in locks:handle.close()
   self.assertEqual(spawn.call_count,1)
   self.assertEqual(spawn.call_args.args[0],entries[1]['command']+['--resume'])
   state=json.loads(record.read_text());backup=Path(state['recoveries'][0]['backup'])
   self.assertEqual((backup/Path(entries[1]['output']).name/'checkpoint_latest.pt').read_bytes(),b'preserve interrupted checkpoint')
   self.assertTrue((backup/'execution_before_resume.json').is_file())
   self.assertEqual(len(state['runs']),2)
   self.assertEqual(state['runs'][0]['status'],'completed')

if __name__=='__main__':unittest.main()
