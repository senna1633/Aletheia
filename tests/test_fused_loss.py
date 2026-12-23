import importlib.util
import unittest

import torch

from model import GPT, GPTConfig


class FusedLossTests(unittest.TestCase):
    def test_cce_requires_cuda(self):
        model = GPT(GPTConfig(vocab_size=64, block_size=8, n_layer=1, n_head=2,
                              n_embd=16, loss_backend="cce"))
        x = torch.zeros((1, 8), dtype=torch.long)
        with self.assertRaisesRegex(RuntimeError, "CUDA"):
            model(x, x)

    @unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("cut_cross_entropy"),
                         "CUDA and cut-cross-entropy required")
    def test_cce_matches_chunked_loss_and_gradients(self):
        torch.manual_seed(9)
        cfg = GPTConfig(vocab_size=256, block_size=16, n_layer=2, n_head=4,
                        n_embd=64, position_encoding="rope")
        reference = GPT(cfg).cuda().bfloat16()
        fused = GPT(GPTConfig(**(vars(cfg) | {"loss_backend": "cce"}))).cuda().bfloat16()
        fused.load_state_dict(reference.state_dict())
        x = torch.randint(0, 256, (2, 16), device="cuda")
        y = torch.randint(0, 256, (2, 16), device="cuda")
        mask = torch.randint(0, 2, (2, 16), device="cuda")
        mask[:, 0] = 1
        _, expected = reference(x, y, mask)
        _, actual = fused(x, y, mask)
        expected.backward()
        actual.backward()
        torch.testing.assert_close(actual.float(), expected.float(), atol=0.03, rtol=0.03)
        for a, b in zip(fused.parameters(), reference.parameters()):
            torch.testing.assert_close(a.grad.float(), b.grad.float(), atol=0.03, rtol=0.1)
