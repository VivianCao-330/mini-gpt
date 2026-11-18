import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

import math,unittest
import torch
from models.gpt import CausalSelfAttention,GPT
from tests.fixtures import BASE
import hashlib
from tests.fixtures import initialize, MODEL_KEYS
CONDITIONS = {
    'mha_kv6_ff1536': (6,1536),
    'gqa_kv3_ff1536': (3,1536),
    'gqa_kv2_ff1536': (2,1536),
    'mqa_kv1_ff1536': (1,1536),
    'gqa_kv2_ff1792': (2,1792),
}
MODEL_FIELDS = (*MODEL_KEYS, 'ffn_bias', 'tied_embedding', 'qk_norm', 'use_ffn_norm', 'sliding_window', 'n_kv_heads')
def build_model(config):
    model = GPT(**{key:config[key] for key in MODEL_FIELDS})
    initialize(model, config['seed'])
    return model
def fingerprint_common(model, ffn_only=False):
    h = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if ffn_only and '.ffn.' not in name:
            continue
        if not ffn_only and ('.ffn.' in name or '.attention.W_k.' in name or '.attention.W_v.' in name):
            continue
        h.update(name.encode())
        h.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

class GQAComparison(unittest.TestCase):
    def test_explicit_per_head_reference_and_gradients(self):
        for kv in (1,2,3,6):
            for qkn,window in ((False,None),(True,3)):
                with self.subTest(kv=kv,qkn=qkn,window=window):
                    torch.manual_seed(42)
                    m=CausalSelfAttention(12,6,qk_norm=qkn,sliding_window=window,n_kv_heads=kv)
                    x=torch.randn(2,5,12,requires_grad=True)
                    actual=m(x)
                    q=m.W_q(x).reshape(2,5,6,2).transpose(1,2)
                    k=m.W_k(x).reshape(2,5,kv,2).transpose(1,2)
                    v=m.W_v(x).reshape(2,5,kv,2).transpose(1,2)
                    if qkn:q,k=m.Q_norm(q),m.K_norm(k)
                    q,k=m.rope(q),m.rope(k)
                    pos=torch.arange(5);dist=pos[:,None]-pos[None,:]
                    blocked=(dist<0) if window is None else ((dist<0)|(dist>=window))
                    heads=[]
                    for h in range(6):
                        group=h//(6//kv)
                        scores=(q[:,h]@k[:,group].transpose(-2,-1))/math.sqrt(2)
                        scores=scores.masked_fill(blocked,float('-inf'))
                        heads.append(torch.softmax(scores,dim=-1)@v[:,group])
                    expected=m.W_o(torch.stack(heads,dim=1).transpose(1,2).reshape(2,5,12))
                    torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-6)
                    grad_a=torch.autograd.grad(actual.square().sum(),(x,*m.parameters()),retain_graph=True)
                    grad_b=torch.autograd.grad(expected.square().sum(),(x,*m.parameters()))
                    for a,b in zip(grad_a,grad_b):
                        torch.testing.assert_close(a,b,rtol=1e-4,atol=1e-5)
                        self.assertTrue(torch.isfinite(a).all())
    def test_default_mha_matches_explicit_six_kv_heads(self):
        torch.manual_seed(42);a=GPT(17,12,6,24,2)
        torch.manual_seed(42);b=GPT(17,12,6,24,2,n_kv_heads=6)
        b.load_state_dict(a.state_dict(),strict=True)
        tokens=torch.tensor([[1,2,3,4]])
        torch.testing.assert_close(a(tokens),b(tokens),rtol=0,atol=0)
    def test_invalid_heads_and_sliding_window(self):
        for kv in (0,-1,4,7,True,2.5,'2'):
            with self.subTest(kv=kv),self.assertRaises(ValueError):CausalSelfAttention(12,6,n_kv_heads=kv)
        for window in (0,-1,True,1.5,'3'):
            with self.subTest(window=window),self.assertRaises(ValueError):CausalSelfAttention(12,6,sliding_window=window)
    def test_propagation_causality_and_shared_initialization(self):
        hashes=[];ffn=[]
        for name,(kv,dff) in CONDITIONS.items():
            c=dict(BASE,d_ff=dff,ffn_bias=True,tied_embedding=False,qk_norm=False,use_ffn_norm=True,sliding_window=None,n_kv_heads=kv,seed=42)
            m=build_model(c);hashes.append(fingerprint_common(m));ffn.append(fingerprint_common(m,ffn_only=True))
            self.assertTrue(all(b.attention.n_kv_heads==kv for b in m.blocks))
            self.assertEqual(sum(p.numel() for p in m.parameters()),14_571_648-8*2*384*(384-kv*64)+8*(dff-1536)*(2*384+1))
            del m
        self.assertEqual(len(set(hashes)),1)
        self.assertEqual(len(set(ffn[:4])),1)
if __name__=='__main__':unittest.main()
