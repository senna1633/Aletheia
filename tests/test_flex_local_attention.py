import importlib.util
import unittest

import torch
import torch.nn.functional as F

from flex_local_attention import local_block_mask


@unittest.skipUnless(importlib.util.find_spec("torch.nn.attention.flex_attention"),
                     "PyTorch FlexAttention required")
class FlexLocalAttentionTests(unittest.TestCase):
    def test_sparse_blocks_cover_exact_window(self):
        length, block = 512, 128
        for window in (1, 127, 128, 129, 173, 1024):
            mask = local_block_mask(length, window, "cpu", block)
            self.check_blocks(mask, length, window, block)

    def check_blocks(self, mask, length, window, block):
        for row in range(length // block):
            count = int(mask.kv_num_blocks[0, 0, row])
            selected = set(mask.kv_indices[0, 0, row, :count].tolist())
            full_count = int(mask.full_kv_num_blocks[0, 0, row])
            full = set(mask.full_kv_indices[0, 0, row, :full_count].tolist())
            for col in full:
                self.assertLessEqual((col + 1) * block - 1, row * block)
                self.assertLess((row + 1) * block - 1 - col * block, window)
            selected |= full
            expected = {
                k // block for q in range(row * block, (row + 1) * block)
                for k in range(max(0, q - window + 1), q + 1)
            }
            self.assertEqual(selected, expected)

    def test_eager_flex_matches_dense(self):
        from torch.nn.attention.flex_attention import flex_attention

        torch.manual_seed(3)
        q = torch.randn(1, 4, 256, 16)
        k = torch.randn(1, 2, 256, 16)
        v = torch.randn(1, 2, 256, 16)
        mask = local_block_mask(256, 97, "cpu")
        actual = flex_attention(q, k, v, block_mask=mask, enable_gqa=True)
        positions = torch.arange(256)
        dense_mask = ((positions[:, None] >= positions[None, :])
                      & (positions[:, None] - positions[None, :] < 97))
        expected = F.scaled_dot_product_attention(
            q, k.repeat_interleave(2, dim=1), v.repeat_interleave(2, dim=1), attn_mask=dense_mask
        )
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)

    @unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("triton"),
                         "CUDA and Triton required")
    def test_compiled_flex_gradients(self):
        from flex_local_attention import flex_local_attention

        q = torch.randn(1, 20, 256, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(1, 4, 256, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        v = torch.randn_like(k, requires_grad=True)
        actual = flex_local_attention(q, k, v, 97)
        pos = torch.arange(256, device="cuda")
        mask = (pos[:, None] >= pos[None, :]) & (pos[:, None] - pos[None, :] < 97)
        ref = F.scaled_dot_product_attention(q, k.repeat_interleave(5, 1),
                                              v.repeat_interleave(5, 1), attn_mask=mask)
        torch.testing.assert_close(actual, ref, atol=0.03, rtol=0.03)
        got = torch.autograd.grad(actual.float().square().sum(), (q, k, v), retain_graph=True)
        expected = torch.autograd.grad(ref.float().square().sum(), (q, k, v))
        for a, b in zip(got, expected):
            torch.testing.assert_close(a, b, atol=0.05, rtol=0.05)


if __name__ == "__main__":
    unittest.main()
