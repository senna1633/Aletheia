import unittest

import torch

from model import GPT, GPTConfig


class RopeTableTests(unittest.TestCase):
    def test_shared_tables_preserve_outputs_and_gradients(self):
        torch.manual_seed(7)
        cfg = GPTConfig(vocab_size=64, block_size=32, n_layer=3, n_head=4,
                        n_kv_head=2, n_embd=32, position_encoding="rope")
        model = GPT(cfg)
        x = torch.randint(0, cfg.vocab_size, (2, 16))
        y = torch.randint(0, cfg.vocab_size, (2, 16))
        _, before = model(x, y)
        before.backward()
        grads = [p.grad.clone() for p in model.parameters()]
        model.zero_grad(set_to_none=True)
        keys = tuple(model.state_dict())
        model.configure_gqa(torch.device("cpu"), torch.float32)
        first = model.blocks[0].attn
        for block in model.blocks:
            self.assertIs(block.attn._rope_cos, first._rope_cos)
            self.assertIs(block.attn._rope_sin, first._rope_sin)
        self.assertEqual(keys, tuple(model.state_dict()))
        _, after = model(x, y)
        after.backward()
        torch.testing.assert_close(after, before)
        for expected, parameter in zip(grads, model.parameters()):
            torch.testing.assert_close(parameter.grad, expected)

    def test_learned_positions_remain_supported(self):
        model = GPT(GPTConfig(vocab_size=32, block_size=8, n_layer=2,
                              n_head=2, n_embd=16, position_encoding="learned"))
        model.configure_gqa(torch.device("cpu"), torch.float32)
        self.assertIsNone(model.blocks[0].attn._rope_cos)


if __name__ == "__main__":
    unittest.main()
