import unittest
import torch
from model import GPT
from moe_study import budget, config_for, split_windows, lr_at, Recorder


class StudyDesign(unittest.TestCase):
    def test_ffn_budget_matching(self):
        for activation in ('relu','swiglu'):
            active=budget(config_for('dense_active_'+activation))
            total=budget(config_for('dense_total_'+activation))
            moe=budget(config_for('moe_aux01_'+activation))
            self.assertEqual(active['active_ffn_parameters_per_token_layer'],moe['active_ffn_parameters_per_token_layer'])
            self.assertEqual(total['ffn_parameters_per_layer'],moe['ffn_parameters_per_layer'])
        self.assertEqual(budget(config_for('dense_active_relu')),budget(config_for('dense_active_swiglu')))

    def test_aux_pair_changes_only_coefficient(self):
        for activation in ('relu','swiglu'):
            a=config_for('moe_aux0_'+activation)
            b=config_for('moe_aux01_'+activation)
            self.assertEqual(a.pop('moe_aux_weight'),0)
            self.assertEqual(b.pop('moe_aux_weight'),.01)
            self.assertEqual(a,b)

    def test_validation_segments_and_schedule(self):
        ids=torch.arange(129*160)
        windows=split_windows(ids,count=128)
        self.assertEqual(sum(y.numel() for x,y in windows),16384)
        for x,y in windows:
            self.assertEqual(x.shape[1],128)
            self.assertTrue(torch.equal(x+1,y))
        self.assertAlmostEqual(lr_at(500,12000),3e-4)
        self.assertAlmostEqual(lr_at(12000,12000),3e-5)

    def test_recorder_reports_raw_gate_mass(self):
        m=GPT(23,16,4,24,2,use_moe=True,num_selectable_experts=4,num_shared_experts=1,top_k=2)
        for block in m.blocks:
            with torch.no_grad():block.ffn.router.weight.zero_()
        recorder=Recorder(m)
        m(torch.randint(23,(2,5)))
        for stats in recorder.take().values():
            self.assertAlmostEqual(stats['selected_gate_mass'],.5)
            self.assertEqual(sum(stats['counts']),20)
        recorder.close()
