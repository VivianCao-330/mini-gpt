import unittest,numpy as np
from confirmation_length import matched_examples
class LengthTests(unittest.TestCase):
 def test_matching_targets_and_document_boundaries(self):
  a=list(range(1100));tokens=np.array(a+[512]+[7]*20+[512]);offsets=[dict(start=0,text_end=1100),dict(start=1101,text_end=1121)]
  cases=matched_examples(tokens,offsets);self.assertEqual(len(cases),1);self.assertEqual(cases[0][0],0)
  for T,(x,y) in cases[0][1].items():
   self.assertEqual(len(x),T);np.testing.assert_array_equal(y,np.arange(1036,1100));self.assertEqual(x[-1],1098)
 def test_insufficient_context_excluded(self):
  self.assertEqual(matched_examples(np.arange(100),[dict(start=0,text_end=100)]),[])
if __name__=='__main__':unittest.main()
