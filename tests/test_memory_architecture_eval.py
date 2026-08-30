import unittest

from evals.run_memory_architecture_eval import load_cases, run_gate_eval


class MemoryArchitectureEvalTests(unittest.TestCase):
    def test_gate_suite_tracks_lookup_savings_against_baseline(self):
        report = run_gate_eval(load_cases())
        summary = report["summary"]

        self.assertEqual(summary["scope_accuracy"]["total"], 18)
        self.assertEqual(summary["required_search_calls"], 5)
        self.assertEqual(summary["gated_search_calls"], 5)
        self.assertEqual(summary["always_search_calls"], 18)
        self.assertEqual(summary["long_term_lookup"]["false_positive"], 0)
        self.assertEqual(summary["long_term_lookup"]["false_negative"], 0)


if __name__ == "__main__":
    unittest.main()
