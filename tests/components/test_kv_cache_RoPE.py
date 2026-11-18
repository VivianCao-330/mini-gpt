import unittest
import torch
from models.gpt import RoPE


class KvCacheRopeTest(unittest.TestCase):
    def test_kv_cache_rope(self):
        rope = RoPE(head_dim=8)

        x = torch.randn(1, 2, 5, 8)

        # 一次性处理全部 5 个位置
        full = rope(x)

        # 前 3 个位置
        first = rope(x[:, :, :3, :], position_offset=0)

        # 后 2 个位置，从 position 3 开始
        second = rope(x[:, :, 3:, :], position_offset=3)

        combined = torch.cat([first, second], dim=2)

        assert torch.allclose(full, combined, atol=1e-6)
