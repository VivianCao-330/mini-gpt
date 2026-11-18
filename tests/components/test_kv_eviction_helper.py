import unittest
import torch
from inference.generate import evict_kv


class KvEvictionHelperTest(unittest.TestCase):
    def test_kv_eviction_helper(self):
        K = torch.randn(1, 2, 6, 8)
        V = torch.randn(1, 2, 6, 8)

        cache = {
            "k": K,
            "v": V,
            "start_position": 0,
            "next_position": 6
        }

        reduced = evict_kv(cache, window_size=3)

        assert reduced["k"].shape == (1, 2, 2, 8)
        assert reduced["v"].shape == (1, 2, 2, 8)

        assert reduced["start_position"] == 4
        assert reduced["next_position"] == 6

        assert torch.equal(reduced["k"], K[:, :, 4:6, :])
        assert torch.equal(reduced["v"], V[:, :, 4:6, :])
