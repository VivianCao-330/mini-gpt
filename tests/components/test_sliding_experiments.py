import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

import copy
import unittest
import torch
from models.gpt import CausalSelfAttention,GPT
from tests.fixtures import BASE
import hashlib
from tests.fixtures import initialize, MODEL_KEYS
CONDITIONS = {'full': None, 'window_32': 32, 'window_64': 64, 'window_128': 128}
MODEL_FIELDS = (*MODEL_KEYS, 'ffn_bias', 'tied_embedding', 'qk_norm', 'use_ffn_norm', 'sliding_window')
def build_model(config):
    model = GPT(**{key:config[key] for key in MODEL_FIELDS})
    initialize(model, config['seed'])
    return model
def fingerprint_common(model):
    h = hashlib.sha256()
    for name, parameter in model.named_parameters():
        h.update(name.encode())
        h.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

class SlidingExperiments(unittest.TestCase):
    def test_single_layer_exact_window_boundary_and_causality(self):
        m=CausalSelfAttention(4,1,use_rope=False,sliding_window=3)
        with torch.no_grad():
            m.W_q.weight.zero_();m.W_k.weight.zero_()
            m.W_v.weight.copy_(torch.eye(4));m.W_o.weight.copy_(torch.eye(4))
        base=torch.zeros(1,6,4)
        for position,expected in [(0,0.0),(1,0.0),(2,1/3),(3,1/3),(4,1/3),(5,0.0)]:
            x=base.clone();x[0,position,0]=1
            self.assertAlmostEqual(m(x)[0,4,0].item(),expected,places=6,msg=f'position {position}')
    def test_full_and_window_128_identical_output_and_gradients(self):
        torch.manual_seed(42)
        full=GPT(17,16,4,32,2,sliding_window=None)
        window=GPT(17,16,4,32,2,sliding_window=128)
        window.load_state_dict(full.state_dict(),strict=True)
        x=torch.randint(0,17,(2,128));a=full(x);b=window(x)
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        a.square().mean().backward();b.square().mean().backward()
        for (na,pa),(nb,pb) in zip(full.named_parameters(),window.named_parameters()):
            self.assertEqual(na,nb);torch.testing.assert_close(pa.grad,pb.grad,rtol=0,atol=0)
    def test_full_window_128_identical_short_training(self):
        torch.manual_seed(42);a=GPT(17,8,2,16,2);b=GPT(17,8,2,16,2,sliding_window=128)
        b.load_state_dict(a.state_dict());oa=torch.optim.AdamW(a.parameters());ob=torch.optim.AdamW(b.parameters())
        x=torch.randint(0,17,(2,16));y=torch.randint(0,17,(2,16))
        for _ in range(3):
            for m,opt in ((a,oa),(b,ob)):
                opt.zero_grad();torch.nn.functional.cross_entropy(m(x).flatten(0,1),y.flatten()).backward();opt.step()
        for (na,pa),(nb,pb) in zip(a.named_parameters(),b.named_parameters()):
            self.assertEqual(na,nb);torch.testing.assert_close(pa,pb,rtol=0,atol=0)
    def test_config_propagation_shapes_and_common_initial_weights(self):
        models=[]
        for name,window in CONDITIONS.items():
            c=dict(BASE,vocab_size=17,d_model=8,n_heads=2,d_ff=16,n_layers=2,
                   ffn_bias=True,tied_embedding=False,qk_norm=False,use_ffn_norm=True,
                   sliding_window=window,seed=42)
            m=build_model(c);models.append(m)
            self.assertTrue(all(b.attention.sliding_window==window for b in m.blocks),name)
            x=torch.tensor([[1,2,3,4]]);self.assertEqual(m(x).shape,(1,4,17))
        self.assertEqual(len({fingerprint_common(m) for m in models}),1)
    def test_invalid_window(self):
        for w in (0,-1,1.5,True,'32'):
            with self.subTest(window=w),self.assertRaises(ValueError):CausalSelfAttention(8,2,sliding_window=w)
    def test_no_window_default_state_dict_compatibility(self):
        torch.manual_seed(42);a=GPT(17,8,2,16,2)
        torch.manual_seed(42);b=GPT(17,8,2,16,2,sliding_window=None)
        b.load_state_dict(a.state_dict(),strict=True)
        x=torch.tensor([[1,2,3]])
        torch.testing.assert_close(a(x),b(x),rtol=0,atol=0)
if __name__=='__main__':unittest.main()
