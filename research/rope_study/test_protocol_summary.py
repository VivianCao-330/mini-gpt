import json,tempfile,unittest
from pathlib import Path
from summarize_protocol import summarize,theoretical_forward_flops,late_window
class SummaryTests(unittest.TestCase):
 def test_pilot_mean_uses_prescribed_five_points(self):
  rows=[dict(step=s,dev_main_loss=float(s)) for s in (1,250,3750,4000,4250,4500,4750,5000)]
  start,values=late_window(rows,5000);self.assertEqual(start,4000);self.assertEqual(values,[4000.,4250.,4500.,4750.,5000.])
  self.assertEqual(late_window(rows[:3],5000),(4000,[]))
  self.assertEqual(late_window([dict(step=s,dev_main_loss=1.) for s in (66000,67000,72000)],72000),(67000,[1.,1.]))
 def test_incomplete_line_and_reuse_are_not_lost(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);run=root/'run';run.mkdir();out=root/'report'
   protocol=dict(model=dict(d_model=32,d_ff=64,n_layers=2,vocab_size=513),total_steps=5000,batch_size=2,context=8,total_parameters=100,trainable_parameters=90,frequency_trainable_parameters=8)
   (run/'protocol.json').write_text(json.dumps(protocol));row=dict(step=1,train_main_loss=5.,dev_main_loss=4.,lr=.0003,frequency_grad_norm_before_clip=.1,processed_train_tokens=16,supervised_train_tokens=15,recorded_elapsed_seconds=1.)
   (run/'loss.jsonl').write_text(json.dumps(row)+'\n'+ '{"step":')
   entry=dict(stage='primary_lr_screen',method='fixed',seed=42,lr=.0003,steps=5000,status='running',output=str(run));reused=dict(stage='factorial_mechanism_discovery',method='standard_frozen',status='running',reused_from=str(run));execution=root/'execution.json';execution.write_text(json.dumps(dict(status='running',runs=[entry,reused])))
   summarize(execution,out);result=json.loads((out/'summary.json').read_text());self.assertEqual(len(result['summaries']),2);self.assertTrue(result['summaries'][1]['is_reused']);self.assertEqual(result['summaries'][0]['recorded_step'],1)
   self.assertIsNone(result['summaries'][0]['late_dev_mean']);self.assertEqual(result['summaries'][0]['late_window_points'],0)
   self.assertTrue((out/'figures/factorial_mechanism_discovery.png').exists())
if __name__=='__main__':unittest.main()
