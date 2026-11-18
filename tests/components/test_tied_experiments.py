import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

import unittest
import torch
from models.gpt import GPT
from tests.fixtures import BASE
import hashlib
from tests.fixtures import initialize, MODEL_KEYS
CONDITIONS = ('untied', 'tied')
MODEL_FIELDS = (*MODEL_KEYS, 'ffn_bias', 'tied_embedding')
def build_model(config):
    # Initialize as untied, copy values, then optionally establish sharing.
    model = GPT(**{key:config[key] for key in MODEL_FIELDS if key != 'tied_embedding'},
                tied_embedding=False)
    initialize(model, config['seed'])
    with torch.no_grad():
        model.lm_head.weight.copy_(model.embedding.weight)
    if config['tied_embedding']:
        model.lm_head.weight = model.embedding.weight
    return model
def fingerprint_state(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

class TiedExperiments(unittest.TestCase):
    def config(self,tied):
        return dict(BASE,vocab_size=17,d_model=8,n_heads=2,d_ff=16,n_layers=2,
                    ffn_bias=True,tied_embedding=tied,seed=42)
    def test_identical_initial_state_and_logits(self):
        u,t=[build_model(self.config(v)) for v in (False,True)]
        self.assertIs(t.embedding.weight,t.lm_head.weight)
        self.assertIsNot(u.embedding.weight,u.lm_head.weight)
        self.assertEqual(fingerprint_state(u),fingerprint_state(t))
        torch.testing.assert_close(u(torch.tensor([[1,2,3]])),t(torch.tensor([[1,2,3]])),rtol=0,atol=0)
        self.assertEqual(sum(p.numel() for p in u.parameters())-sum(p.numel() for p in t.parameters()),17*8)
    def test_shared_gradient_is_sum_of_both_untied_paths(self):
        u,t=[build_model(self.config(v)) for v in (False,True)]
        x=torch.tensor([[1,2,3]]);y=torch.tensor([[2,3,4]])
        for m in (u,t):
            torch.nn.functional.cross_entropy(m(x).flatten(0,1),y.flatten()).backward()
        torch.testing.assert_close(t.embedding.weight.grad,u.embedding.weight.grad+u.lm_head.weight.grad)
        opt=torch.optim.AdamW(t.parameters(),lr=0.0003)
        self.assertEqual(sum(p is t.embedding.weight for g in opt.param_groups for p in g['params']),1)
        opt.step()
        self.assertIs(t.embedding.weight,t.lm_head.weight)
        self.assertTrue(torch.isfinite(t.embedding.weight).all())
    def test_reload_preserves_alias(self):
        original=build_model(self.config(True))
        loaded=GPT(**{k:v for k,v in self.config(True).items() if k in ('vocab_size','d_model','n_heads','d_ff','n_layers','activation','use_rope','ffn_bias','tied_embedding')})
        loaded.load_state_dict(original.state_dict(),strict=True)
        self.assertIs(loaded.embedding.weight,loaded.lm_head.weight)
if __name__=='__main__':unittest.main()
