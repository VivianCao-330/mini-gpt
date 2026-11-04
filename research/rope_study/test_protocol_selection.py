import unittest
from run_protocol import select_lr,flags
class SelectionTests(unittest.TestCase):
 def test_tie_failure_and_clear_improvement(self):
  entries=[dict(lr=.0001,score=1.00005),dict(lr=.0003,score=1.0),dict(lr=.001,status='failed')]
  self.assertEqual(select_lr(entries)['lr'],.0001)
  entries[1]['score']=.999
  self.assertEqual(select_lr(entries)['lr'],.0003)
  self.assertIsNone(select_lr([dict(lr=.001,status='failed')]))
 def test_original_reference_cli_is_distinct(self):
  common=dict(initialization='random',sharing='layer',parameterization='direct')
  self.assertNotEqual(flags(common),flags(dict(common,independent_layer_initialization=True)))
if __name__=='__main__':unittest.main()
