import unittest

import torch
import torch.nn.functional as F

from model import GPT, GPTConfig, local_causal_attention


class HybridAttentionTests(unittest.TestCase):
    def test_local_matches_dense_mask_and_gradients(self):
        torch.manual_seed(11)
        q, k, v = [torch.randn(2, 3, 19, 8, requires_grad=True) for _ in range(3)]
        pos = torch.arange(19)
        mask = (pos[None, :] <= pos[:, None]) & (pos[None, :] > pos[:, None] - 5)
        expected = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        actual = local_causal_attention(q, k, v, 5, chunk_size=4)
        torch.testing.assert_close(actual, expected)
        ref_grad = torch.autograd.grad(expected.square().sum(), (q, k, v), retain_graph=True)
        got_grad = torch.autograd.grad(actual.square().sum(), (q, k, v))
        for got, ref in zip(got_grad, ref_grad):
            torch.testing.assert_close(got, ref)

    def test_hybrid_cached_decode_matches_full(self):
        torch.manual_seed(12)
        cfg = GPTConfig(vocab_size=64, block_size=24, n_layer=4, n_head=4,
                        n_kv_head=2, n_embd=32, position_encoding="rope",
                        local_window=5, global_every=3)
        model = GPT(cfg).eval()
        self.assertEqual([b.attn.local_window for b in model.blocks], [5, 5, 0, 0])
        x = torch.randint(0, 64, (1, 14))
        with torch.no_grad():
            expected, _ = model(x)
            _, cache = model(x[:, :8], use_cache=True)
            logits, cache = model(x[:, 8:11], past_kv=cache, use_cache=True)
            torch.testing.assert_close(logits, expected[:, 8:11], atol=1e-5, rtol=1e-5)
            logits, _ = model(x[:, 11:], past_kv=cache, use_cache=True)
            torch.testing.assert_close(logits, expected[:, 11:], atol=1e-5, rtol=1e-5)

    def test_invalid_configuration(self):
        with self.assertRaises(ValueError):
            GPTConfig(local_window=-1)
        with self.assertRaises(ValueError):
            GPTConfig(global_every=1)
        with self.assertRaises(ValueError):
            GPTConfig(loss_backend="unknown")


if __name__ == "__main__":
    unittest.main()
