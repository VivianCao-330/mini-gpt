import unittest,math,torch
from generation_evaluation import sample_cached,repetition
class AlwaysEOS(torch.nn.Module):
 def forward(self,x,**kwargs):
  logits=torch.full((*x.shape,513),-1000.);logits[...,512]=1000.
  return logits,[]
class GenerationTests(unittest.TestCase):
 def test_eos_sampling_and_seed(self):
  for seed in (2026,2027):self.assertEqual(sample_cached(AlwaysEOS(),[1,2],seed,128,512,'cpu'),[512])
 def test_repetition_definition(self):
  self.assertEqual(repetition([1,2]),0.)
  self.assertEqual(repetition([1,1,1,1]),.5)
if __name__=='__main__':unittest.main()
