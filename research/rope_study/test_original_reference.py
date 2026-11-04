import unittest,torch
from study_model import make_study_model,StudyRoPE
class OriginalReference(unittest.TestCase):
 def test_original_frequency_rng_and_common_weights(self):
  config=dict(vocab_size=32,d_model=32,n_heads=4,d_ff=64,n_layers=2)
  a=make_study_model(config,42,'random','layer','direct',independent_layer_initialization=True)
  b=make_study_model(config,42,'random','layer','direct')
  mods=[x for x in a.modules() if isinstance(x,StudyRoPE)];g=torch.Generator().manual_seed(100042)
  for m in mods:
   base=m.base_frequency;expected=(base.min().log()+(base.max().log()-base.min().log())*torch.rand(base.shape,generator=g)).exp()
   torch.testing.assert_close(m.frequency(),expected,rtol=0,atol=0)
  self.assertFalse(torch.equal(mods[0].frequency(),mods[1].frequency()))
  for name,value in a.state_dict().items():
   if 'rope.' not in name:torch.testing.assert_close(value,b.state_dict()[name],rtol=0,atol=0)
if __name__=='__main__':unittest.main()
