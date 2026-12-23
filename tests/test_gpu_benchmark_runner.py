import unittest

from tools.run_gpu_benchmarks import (
    benchmark_cases, parse_metrics, parse_profile, recommend_case, summarize, training_flags, tuning_cases,
)


class BenchmarkRunnerTests(unittest.TestCase):
    def test_metrics_and_summary(self):
        metrics = parse_metrics("[bench] 5,092 tokens/s, 1.609 s/step, "
                                "peak allocated 5.71 GB, peak reserved 6.51 GB")
        self.assertEqual(metrics["tokens_per_second"], 5092)
        rows = [{"case": "a", "status": "ok", "metrics": metrics},
                {"case": "a", "status": "timeout", "metrics": None}]
        summary = summarize(rows)["a"]
        self.assertEqual(summary["median_tokens_per_second"], 5092)
        self.assertEqual(summary["statuses"]["timeout"], 1)
        self.assertIsNone(parse_metrics("CUDA out of memory"))

    def test_optional_cases(self):
        base = benchmark_cases()
        extended = benchmark_cases(include_long=True, include_compile=True, optional=True)
        self.assertGreater(len(extended), len(base))
        self.assertIn("32768-hybrid-fused", [case[0] for case in extended])

    def test_profile_parsing(self):
        line = '[bench-profile] CUDA stream milliseconds per optimizer step: {"forward_loss": 12.5}'
        self.assertEqual(parse_profile(line), {"forward_loss": 12.5})
        self.assertIsNone(parse_profile("[bench-profile] malformed"))
        self.assertIsNone(parse_profile(line + " invalid"))

    def test_tuning_preserves_token_batch_and_filters_incomplete_runs(self):
        cases = tuning_cases(512, 8192)
        self.assertTrue(all(context * batch * accum == 8192
                            for _, context, batch, accum, _, _ in cases))
        with self.assertRaises(ValueError):
            tuning_cases(512, 1000)
        groups = {
            "fast": {"successful_runs": 2, "median_tokens_per_second": 100, "max_reserved_gb": 8},
            "safe": {"successful_runs": 2, "median_tokens_per_second": 90, "max_reserved_gb": 6},
            "partial": {"successful_runs": 1, "median_tokens_per_second": 200, "max_reserved_gb": 5},
        }
        self.assertEqual(recommend_case(groups, 2, 7), "safe")
        self.assertEqual(recommend_case(groups, 2), "fast")
        self.assertIsNone(recommend_case(groups, 3))
        flags = training_flags(cases[0][0], cases, "775m", "adafactor", "chunked", 0)
        self.assertIn("--batch-size", flags)
        self.assertIsNone(training_flags(None, cases, "775m", "adafactor", "chunked", 0))
