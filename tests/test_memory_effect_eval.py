import unittest

from evals.run_memory_effect_eval import _relevant_session_recall_at_3


class LongTermRetrievalMetricTests(unittest.TestCase):
    def test_recall_at_three_deduplicates_session_results(self):
        hits = [
            {"metadata": {"session_id": "hypertension"}},
            {"metadata": {"session_id": "hypertension"}},
            {"metadata": {"session_id": "diabetes"}},
        ]

        recall = _relevant_session_recall_at_3(
            hits,
            ["hypertension", "diabetes", "asthma"],
        )

        self.assertAlmostEqual(recall, 2 / 3)


if __name__ == "__main__":
    unittest.main()
