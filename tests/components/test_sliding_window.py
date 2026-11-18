import unittest
import torch


class SlidingWindowTest(unittest.TestCase):
    def test_sliding_window(self):
        T = 5
        W = 3

        positions = torch.arange(T)

        distance = positions[:, None] - positions[None, :]

        blocked = (distance < 0) | (distance >= W)

        expected = torch.tensor([
            [False, True,  True,  True,  True ],
            [False, False, True,  True,  True ],
            [False, False, False, True,  True ],
            [True,  False, False, False, True ],
            [True,  True,  False, False, False]
        ])

        assert torch.equal(blocked, expected)
