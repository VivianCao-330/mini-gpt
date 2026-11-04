import unittest,torch
from corpus_sampler import PackedCorpus,EpochSampler
class CorpusTests(unittest.TestCase):
 def test_boundaries_epoch_resume(self):
  c=PackedCorpus('corpus_build_smoke','train',8);a=EpochSampler(c,42);b=EpochSampler(c,42)
  for _ in range(3):
   for x,y in zip(a.next(4,'cpu'),b.next(4,'cpu')):torch.testing.assert_close(x,y,rtol=0,atol=0)
  state=a.state_dict();expected=a.next(4,'cpu');b.load_state_dict(state)
  for x,y in zip(expected,b.next(4,'cpu')):torch.testing.assert_close(x,y,rtol=0,atol=0)
  masks=0
  for i in range(c.block_count):
   x,y,docs=c.block(i)
   self.assertTrue((y[:-1][docs[:-1]!=docs[1:]]==-100).all());masks+=int((y==-100).sum())
  self.assertGreater(masks,0)
 def test_dev_join(self):
  c=PackedCorpus('corpus_build_smoke','dev',8);self.assertGreater(c.block_count,0)
if __name__=='__main__':unittest.main()
