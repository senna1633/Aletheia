import unittest

from tools.estimate_training import (
    estimate, estimate_mix, flops_per_token, hybrid_flops_per_token, parse_context_values,
)


class EstimateTests(unittest.TestCase):
    def test_baseline_and_long_context(self):
        options = dict(tokens=20e9, hours=300, baseline_tps=4572, baseline_context=512,
                       parameters=787679616, layers=37, width=1280)
        baseline = estimate(context=512, **options)
        long = estimate(context=32768, **options)
        self.assertAlmostEqual(baseline["estimated_tps"], 4572)
        self.assertAlmostEqual(baseline["required_tps"], 18518.5185, places=3)
        self.assertGreater(long["estimated_hours"], baseline["estimated_hours"])

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            estimate(tokens=0, hours=1, baseline_tps=1, baseline_context=1,
                     context=1, parameters=1, layers=1, width=1)

    def test_attention_cost_increases_with_context(self):
        self.assertGreater(flops_per_token(100, 2, 8, 100), flops_per_token(100, 2, 8, 10))

    def test_hybrid_attention(self):
        dense = flops_per_token(1000, 12, 32, 4096)
        self.assertAlmostEqual(dense, hybrid_flops_per_token(1000, 12, 32, 4096, 4096, 6))
        self.assertLess(hybrid_flops_per_token(1000, 12, 32, 4096, 256, 6), dense)
        with self.assertRaises(ValueError):
            hybrid_flops_per_token(1000, 12, 32, 4096, 256, 0)

    def test_final_layer_is_global(self):
        parameters, layers, width, context, window = 1000, 7, 32, 4096, 256
        expected = 6 * parameters + 6 * width * (
            2 * context + 5 * window * (2 - window / context)
        )
        self.assertAlmostEqual(
            hybrid_flops_per_token(parameters, layers, width, context, window, 6), expected
        )

    def test_mix_uses_time_weighted_rate(self):
        rates = parse_context_values(["512:100", "32768:25"])
        weights = parse_context_values(["512:3", "32768:1"])
        result = estimate_mix(10000, rates, weights)
        self.assertAlmostEqual(result["tokens_per_second"], 10000 / (75 + 100))
        self.assertAlmostEqual(result["hours"], 175 / 3600)
        with self.assertRaises(ValueError):
            estimate_mix(100, {512: 100}, weights)
        with self.assertRaises(ValueError):
            parse_context_values(["512:1", "512:2"])
