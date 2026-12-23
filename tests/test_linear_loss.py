import unittest

import torch
import torch.nn.functional as F

from linear_loss import linear_chunked_cross_entropy
from model import GPT, GPTConfig


class LinearLossTests(unittest.TestCase):
    def test_loss_and_first_order_gradients_match_dense(self):
        torch.manual_seed(7)
        for masked in (False, True):
            h = torch.randn(17, 12, requires_grad=True)
            w = torch.randn(31, 12, requires_grad=True)
            targets = torch.randint(0, 31, (17,))
            targets[2] = -100
            mask = torch.rand(17) if masked else None
            dense = F.cross_entropy(F.linear(h, w), targets, reduction="none")
            expected = ((dense * mask).sum() / mask.sum() if masked
                        else dense.sum() / (targets != -100).sum())
            actual = linear_chunked_cross_entropy(h, w, targets, mask, chunk_size=4)
            torch.testing.assert_close(actual, expected)
            ref = torch.autograd.grad(expected * 0.37, (h, w))
            got = torch.autograd.grad(actual * 0.37, (h, w))
            for a, b in zip(got, ref):
                torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)

    def test_model_tied_embedding_receives_gradients(self):
        cfg = GPTConfig(vocab_size=32, block_size=8, n_layer=2, n_head=2, n_embd=16,
                        loss_backend="linear-chunked")
        model = GPT(cfg)
        x = torch.randint(0, 32, (2, 8))
        _, loss = model(x, x)
        loss.backward()
        self.assertIs(model.lm_head.weight, model.wte.weight)
        self.assertTrue(torch.isfinite(model.wte.weight.grad).all())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_bfloat16_autocast_gradients(self):
        torch.manual_seed(8)
        h = torch.randn(64, 32, device="cuda", requires_grad=True)
        w = torch.randn(128, 32, device="cuda", requires_grad=True)
        t = torch.randint(0, 128, (64,), device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ref = F.cross_entropy(F.linear(h, w), t)
            actual = linear_chunked_cross_entropy(h, w, t, chunk_size=16)
        torch.testing.assert_close(actual, ref, atol=0.02, rtol=0.01)
        ref_grad = torch.autograd.grad(ref, (h, w))
        got_grad = torch.autograd.grad(actual, (h, w))
        for a, b in zip(got_grad, ref_grad):
            torch.testing.assert_close(a, b, atol=0.003, rtol=0.05)


if __name__ == "__main__":
    unittest.main()
