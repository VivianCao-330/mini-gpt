import pickle,unittest,math,tempfile
from pathlib import Path
import torch
from retrieval_probe import cases,candidate_scores,ANSWERS,selected_final_checkpoints
from corpus_sampler import digest
from tokenizer import encode
class Uniform(torch.nn.Module):
 def forward(self,x):return torch.zeros((*x.shape,513),device=x.device)
class RetrievalTests(unittest.TestCase):
 def test_checkpoint_selection_rejects_changed_files_and_duplicate_runs(self):
  with tempfile.TemporaryDirectory() as folder:
   checkpoint=Path(folder)/'checkpoint.pt';checkpoint.write_bytes(b'fixture')
   record=dict(method='fixed',seed=43,choice='final',step=72000,checkpoint=str(checkpoint),checkpoint_sha256=digest(checkpoint),protocol={'sources':{}})
   runs=[dict(method='fixed',seed=43)]
   self.assertEqual(selected_final_checkpoints([record],runs),[record])
   with self.assertRaises(ValueError):selected_final_checkpoints([record,record],runs)
   with self.assertRaises(ValueError):selected_final_checkpoints([dict(record,step=5000)],runs)
   checkpoint.write_bytes(b'changed')
   with self.assertRaises(RuntimeError):selected_final_checkpoints([record],runs)
 def test_balance_candidates_and_positive_control(self):
  with open('data/bpe_merges.pkl','rb') as f:merges=pickle.load(f)
  rows=cases();self.assertEqual(len(rows),48)
  self.assertTrue(all(sum(r['gold']==a for r in rows)==12 for a in ANSWERS))
  for case in rows:
   prefix=encode(case['prompt'],merges)
   for answer in ANSWERS:
    full=encode(case['prompt']+answer,merges);self.assertEqual(full[:len(prefix)],prefix);self.assertEqual(len(full)-len(prefix),3)
  scores,_=candidate_scores(Uniform(),rows[0]['prompt'],merges,'cpu')
  for value in scores:self.assertAlmostEqual(value,3*math.log(513),places=4)
  unique={r['prompt'] for r in rows if r['distractor_records']==0};self.assertEqual(len(unique),4)
if __name__=='__main__':unittest.main()
