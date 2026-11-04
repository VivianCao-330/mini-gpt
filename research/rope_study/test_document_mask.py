import unittest,torch
from study_model import make_study_model
class DocumentTests(unittest.TestCase):
 def test_no_cross_document_leakage(self):
  m=make_study_model(dict(vocab_size=32,d_model=32,n_heads=4,d_ff=64,n_layers=2),42)
  x=torch.tensor([[1,2,3,4,5,6]]);z=x.clone();z[:,:3]=torch.tensor([[8,9,10]]);ids=torch.tensor([[0,0,0,1,1,1]])
  torch.testing.assert_close(m(x,document_ids=ids)[:,3:],m(z,document_ids=ids)[:,3:],rtol=0,atol=0)
  self.assertFalse(torch.equal(m(x)[:,3:],m(z)[:,3:]))
  a,c=m(x[:,:3],use_cache=True);b,c=m(x[:,3:],past_key_values=c,use_cache=True)
  torch.testing.assert_close(torch.cat([a,b],1),m(x),atol=1e-5,rtol=1e-5)
 def test_one_document_matches_ordinary_path(self):
  for param in ('direct','log'):
   m=make_study_model(dict(vocab_size=32,d_model=32,n_heads=4,d_ff=64,n_layers=2),42,parameterization=param)
   x=torch.tensor([[1,2,3,4]]);torch.testing.assert_close(m(x),m(x,document_ids=torch.zeros_like(x)),rtol=0,atol=0)
if __name__=='__main__':unittest.main()
