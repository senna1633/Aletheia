import unittest

import torch

from context_curriculum import context_at_step, microbatch_plan, parse_curriculum, plan_curriculum
from model import GPT, GPTConfig


class CurriculumTests(unittest.TestCase):
    def test_microbatch_cap_preserves_tokens(self):
        for context in (512, 4096, 32768):
            batch, accum = microbatch_plan(context, 32768, 1, 1, 4)
            self.assertLessEqual(batch, 4)
            self.assertEqual(context * batch * accum, 32768)
        self.assertEqual(microbatch_plan(512, 32768, 1, 2), (64, 2))
        with self.assertRaises(ValueError):
            microbatch_plan(300, 32768, 1, 1)

    def test_fixed_step_boundaries(self):
        stages = parse_curriculum("512:90,4096:8,32768:2")
        plan = plan_curriculum(stages, 100)
        self.assertEqual(plan, [(512, 90), (4096, 98), (32768, 100)])
        self.assertEqual(context_at_step(plan, 89), 512)
        self.assertEqual(context_at_step(plan, 90), 4096)
        self.assertEqual(context_at_step(plan, 98), 32768)

    def test_invalid_plans(self):
        for spec in ("", "512:0", "4096:1,512:1", "3:1,8:1", "512:nan"):
            with self.assertRaises(ValueError):
                parse_curriculum(spec)
        with self.assertRaises(ValueError):
            plan_curriculum([(8, 1), (16, 1)], 1)

    def test_suffix_loss_matches_masked_loss(self):
        torch.manual_seed(4)
        model = GPT(GPTConfig(vocab_size=64, block_size=16, n_layer=2,
                              n_head=4, n_embd=32, position_encoding="rope"))
        x, y = (torch.randint(0, 64, (2, 16)) for _ in range(2))
        mask = torch.zeros_like(y)
        mask[:, -4:] = 1
        _, full = model(x, y, mask)
        _, suffix = model(x, y, mask, loss_last_n=4)
        torch.testing.assert_close(full, suffix)


if __name__ == "__main__":
    unittest.main()
