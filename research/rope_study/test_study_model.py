import unittest,torch
from study_model import make_study_model,StudyRoPE
class StudyTests(unittest.TestCase):
 def test_factor_initialization(self):
  config=dict(vocab_size=32,d_model=32,n_heads=4,d_ff=64,n_layers=2,qk_norm=True)
  for init in ('standard','random'):
   reference=None
   for sharing in ('global','layer'):
    for param in ('direct','log'):
     m=make_study_model(config,42,init,sharing,param)
     mods=[x for x in m.modules() if isinstance(x,StudyRoPE)]
     torch.testing.assert_close(mods[0].frequency(),mods[1].frequency())
     self.assertEqual(mods[0].frequency_parameter is mods[1].frequency_parameter,sharing=='global')
     if reference is None:reference=m
     x=torch.tensor([[1,2,3,4,5]])
     torch.testing.assert_close(m(x),reference(x),atol=1e-6,rtol=1e-6)
     m(x).square().mean().backward()
     for mod in mods:self.assertTrue(torch.isfinite(mod.frequency_parameter.grad).all())
     clone=make_study_model(config,42,init,sharing,param);clone.load_state_dict(m.state_dict())
     with torch.no_grad():
      first,c=clone(x[:,:2],use_cache=True);second,c=clone(x[:,2:],past_key_values=c,use_cache=True)
      torch.testing.assert_close(torch.cat([first,second],1),clone(x),atol=1e-5,rtol=1e-5)
if __name__=='__main__':unittest.main()
