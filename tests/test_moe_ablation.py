import unittest
import torch
from model import GPT
from moe_ablation import RoutingRecorder


class RoutingDiagnostics(unittest.TestCase):
    def test_counts_probabilities_eval_and_output(self):
        torch.manual_seed(42)
        m=GPT(23,16,4,24,2,use_moe=True,num_selectable_experts=4,top_k=2)
        x=torch.randint(23,(2,5))
        expected=m(x)
        recorder=RoutingRecorder(m)
        actual=m(x)
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        stats=recorder.snapshot()
        self.assertEqual(len(stats),2)
        for row in stats.values():
            self.assertEqual(row['tokens'],10)
            self.assertEqual(sum(row['expert_counts']),20)
            self.assertAlmostEqual(sum(row['expert_load']),1,places=6)
            self.assertAlmostEqual(sum(row['expert_importance']),1,places=6)
        for row in recorder.values.values():
            self.assertFalse(row['probability_sum'].requires_grad)
        m.eval(); m(x)
        self.assertEqual(recorder.snapshot(),stats)
        recorder.snapshot(reset=True)
        self.assertEqual(recorder.snapshot(),{})
        recorder.close()

    def test_dense_has_no_routes(self):
        m=GPT(23,16,4,24,2)
        recorder=RoutingRecorder(m)
        m(torch.randint(23,(2,5)))
        self.assertEqual(recorder.snapshot(),{})
        recorder.close()
