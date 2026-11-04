import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import unittest
import torch
# Component ablations belong to the isolated research model.
# Keep the main learning/MoE model independent of these options.
from research.rope_study.model import GPT, RMSNorm, RoPE
class ComponentOptions(unittest.TestCase):
 def make(self,**kw):
  return GPT(32,32,4,64,2,qk_norm=True,mtp_block_num=2,**kw)
 def test_legacy_defaults(self):
  torch.manual_seed(42);a=self.make()
  torch.manual_seed(42);b=self.make(attention_bias=False,head_bias=False,learnable_rope=False,norm_type='rms')
  for k,v in a.state_dict().items():torch.testing.assert_close(v,b.state_dict()[k],rtol=0,atol=0)
 def test_all_norms_and_biases(self):
  m=self.make(norm_type='layer',norm_bias=True,attention_bias=True,head_bias=True,ffn_bias=True)
  self.assertFalse(any(isinstance(x,RMSNorm) for x in m.modules()))
  self.assertEqual(sum(isinstance(x,torch.nn.LayerNorm) for x in m.modules()),23)
  self.assertIsNotNone(m.lm_head.bias)
 def test_learned_frequency_gradients_reload_cache(self):
  torch.manual_seed(42);a=self.make()
  b=self.make(learnable_rope=True);b.load_state_dict(a.state_dict())
  t=torch.randint(0,32,(2,7));x=t[:,:-1]
  torch.testing.assert_close(a(x),b(x),rtol=0,atol=0)
  main,aux=b(x,return_mtp=True,full_tokens=t);(main.square().mean()+sum(z.square().mean() for z in aux)).backward()
  for m in b.modules():
   if isinstance(m,RoPE):
    self.assertIsInstance(m.inv_freq,torch.nn.Parameter);self.assertTrue(torch.isfinite(m.inv_freq.grad).all());self.assertGreater(m.inv_freq.grad.abs().sum().item(),0)
  for opts in ({'learnable_rope':True},{'norm_type':'layer','attention_bias':True,'head_bias':True}):
   m=self.make(**opts).eval();clone=self.make(**opts);clone.load_state_dict(m.state_dict())
   with torch.no_grad():
    first,c=m(x[:,:2],use_cache=True);second,c=m(x[:,2:],past_key_values=c,use_cache=True)
    torch.testing.assert_close(torch.cat([first,second],1),m(x),atol=1e-5,rtol=1e-5)


class ExperimentModelIsolation(unittest.TestCase):
 def test_entrypoints_target_research_model(self):
  import importlib
  import model as main_model
  from activation_experiments import initialize
  from research.rope_study.model import TokenEmbedding
  for name in ('component_ablation', 'rope_long_ablation',
               'rope_random_ablation', 'rope_scaled_ablation',
               'rope_recipe_ablation'):
   with self.subTest(entrypoint=name):
    entrypoint = importlib.import_module(name)
    self.assertIs(entrypoint.GPT, GPT)
    self.assertIsNot(entrypoint.GPT, main_model.GPT)
    self.assertIs(entrypoint.TokenEmbedding, TokenEmbedding)
  # Named initialization must initialize the research embedding too.
  a = GPT(32, 32, 4, 64, 2)
  b = GPT(32, 32, 4, 64, 2)
  initialize(a, 42, embedding_type=TokenEmbedding)
  initialize(b, 42, embedding_type=TokenEmbedding)
  for name, value in a.state_dict().items():
   torch.testing.assert_close(value, b.state_dict()[name], rtol=0, atol=0)
