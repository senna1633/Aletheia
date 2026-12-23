import unittest

import numpy as np

from training_windows import window_starts


class WindowStartsTests(unittest.TestCase):
    def starts(self, **overrides):
        options = dict(seed=42, rank=0, step=12, micro_step=0,
                       token_count=10000, block_size=128, batch_size=32)
        return window_starts(**(options | overrides))

    def test_repeated_step_is_independent_of_global_rng(self):
        expected = self.starts()
        np.random.random(100)
        np.testing.assert_array_equal(expected, self.starts())
        self.assertTrue(np.all(expected >= 0))
        self.assertTrue(np.all(expected < 10000 - 128 - 1))

    def test_worker_step_and_microbatch_have_distinct_streams(self):
        original = self.starts()
        for change in (dict(rank=1), dict(step=13), dict(micro_step=1), dict(seed=43)):
            self.assertFalse(np.array_equal(original, self.starts(**change)))

    def test_invalid_dimensions(self):
        for change in (dict(seed=-1), dict(rank=-1), dict(step=-1),
                       dict(micro_step=-1), dict(block_size=0), dict(batch_size=0),
                       dict(token_count=129)):
            with self.assertRaises(ValueError):
                self.starts(**change)


if __name__ == "__main__":
    unittest.main()
