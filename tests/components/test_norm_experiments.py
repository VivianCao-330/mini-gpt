import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

import unittest
import torch
from models.gpt import GPT, TransformerBlock
from tests.fixtures import BASE
import hashlib
from tests.fixtures import initialize, MODEL_KEYS
CONDITIONS = {'both': (True, True), 'qk_only': (True, False),
              'ffn_only': (False, True), 'neither': (False, False)}
MODEL_FIELDS = (*MODEL_KEYS, 'ffn_bias', 'tied_embedding', 'qk_norm', 'use_ffn_norm')
def build_model(config):
    model = GPT(**{key:config[key] for key in MODEL_FIELDS})
    initialize(model, config['seed'])
    return model
def fingerprint_common(model):
    h = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if '.norm2.' in name or '.Q_norm.' in name or '.K_norm.' in name:
            continue
        h.update(name.encode())
        h.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

class NormExperiments(unittest.TestCase):
    def test_four_combinations_shapes_causality_and_gradients(self):
        models=[]
        for name,(qk,ffn) in CONDITIONS.items():
            with self.subTest(condition=name):
                c=dict(BASE,vocab_size=17,d_model=8,n_heads=2,d_ff=16,n_layers=2,
                       ffn_bias=True,tied_embedding=False,qk_norm=qk,use_ffn_norm=ffn,seed=42)
                m=build_model(c);models.append(m)
                for b in m.blocks:
                    self.assertEqual(b.attention.qk_norm,qk)
                    self.assertEqual(hasattr(b.attention,'Q_norm'),qk)
                    self.assertEqual(hasattr(b.attention,'K_norm'),qk)
                    self.assertEqual(b.use_ffn_norm,ffn)
                    self.assertEqual(hasattr(b,'norm2'),ffn)
                x=torch.tensor([[1,2,3,4]]);z=x.clone();z[0,-1]=5
                y=m(x);self.assertEqual(y.shape,(1,4,17))
                torch.testing.assert_close(y[:,:-1],m(z)[:,:-1])
                y.square().mean().backward()
                for pname,p in m.named_parameters():
                    self.assertIsNotNone(p.grad,pname)
                    self.assertTrue(torch.isfinite(p.grad).all(),pname)
        self.assertEqual(len({fingerprint_common(m) for m in models}),1)
    def test_ffn_receives_normalized_or_raw_residual(self):
        for enabled in (False,True):
            b=TransformerBlock(8,2,16,use_ffn_norm=enabled)
            x=torch.randn(2,3,8);seen=[]
            hook=b.ffn.register_forward_pre_hook(lambda module,args:seen.append(args[0].detach().clone()))
            b(x);hook.remove()
            residual=x+b.attention(b.norm1(x))
            expected=b.norm2(residual) if enabled else residual
            torch.testing.assert_close(seen[0],expected)
    def test_qk_norm_is_applied_before_rope(self):
        b=TransformerBlock(8,2,16,qk_norm=True);a=b.attention
        x=torch.randn(2,3,8);received=[]
        hook=a.rope.register_forward_pre_hook(lambda module,args:received.append(args[0].detach().clone()))
        a(x);hook.remove()
        for actual,projection,norm in zip(received,(a.W_q,a.W_k),(a.Q_norm,a.K_norm)):
            projected=projection(x).reshape(2,3,2,4).transpose(1,2)
            torch.testing.assert_close(actual,norm(projected))
    def test_default_matches_explicit_baseline_and_checkpoint_layout(self):
        torch.manual_seed(42);a=GPT(17,8,2,16,2)
        torch.manual_seed(42);b=GPT(17,8,2,16,2,qk_norm=False,use_ffn_norm=True)
        b.load_state_dict(a.state_dict(),strict=True)
        x=torch.tensor([[1,2,3]])
        torch.testing.assert_close(a(x),b(x),rtol=0,atol=0)
if __name__=='__main__':unittest.main()
