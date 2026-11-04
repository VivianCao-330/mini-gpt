import json,tempfile,unittest,math
from pathlib import Path
import numpy as np,torch
from sealed_evaluation import gate,full_nll
class Uniform(torch.nn.Module):
 def forward(self,x,**kw):return torch.zeros((*x.shape,513),device=x.device)
class SealedTests(unittest.TestCase):
 def test_gate_rejects_before_test_access(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'execution.json';p.write_text(json.dumps({'status':'waiting_for_corpus','runs':[]}))
   with self.assertRaises(RuntimeError):gate(p)
   p.write_text(json.dumps({'status':'training_complete_test_still_sealed','runs':[]}))
   with self.assertRaises(RuntimeError):gate(p)
 def test_all_targets_and_tail_accounted_for(self):
  tokens=np.array([1,2,512,3,4,5,512],dtype=np.uint16);ends=np.array([2,6])
  for T in (1,2,4,8):
   result=full_nll(Uniform(),tokens,ends,T,2,'cpu');self.assertEqual(result['scored_tokens'],5);self.assertEqual(result['document_scored_tokens'],[2,3]);self.assertAlmostEqual(result['nll'],math.log(513),places=5)
if __name__=='__main__':unittest.main()
