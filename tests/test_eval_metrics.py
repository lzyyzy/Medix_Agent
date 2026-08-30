"""Focused tests for source-document retrieval ranking metrics."""
import unittest

from evals.metrics import collapse_ranked_chunks, score_ranked_retrieval_case


def _hit(filename, score=0.9):
    return {
        "id": filename,
        "score": score,
        "metadata": {"filename": filename},
    }


class RankingMetricTests(unittest.TestCase):
    def test_overlapping_chunks_are_collapsed_by_source_document(self):
        hits = [
            _hit("a.txt", 0.9),
            _hit("a.txt", 0.8),
            _hit("b.txt", 0.7),
        ]

        documents = collapse_ranked_chunks(hits)

        self.assertEqual([item["doc_key"] for item in documents], ["a.txt", "b.txt"])
        self.assertEqual(documents[1]["first_chunk_rank"], 3)

    def test_recall_mrr_and_ndcg_use_graded_qrels(self):
        case = {
            "id": "metric_case",
            "query": "test",
            "qrels": {"a.txt": 3, "b.txt": 1},
        }
        scored = score_ranked_retrieval_case(
            case,
            [_hit("noise.txt"), _hit("b.txt"), _hit("a.txt")],
        )

        self.assertEqual(scored["first_relevant_rank"], 2)
        self.assertEqual(scored["metrics"]["recall_at_1"], 0.0)
        self.assertEqual(scored["metrics"]["recall_at_3"], 1.0)
        self.assertEqual(scored["metrics"]["mrr_at_10"], 0.5)
        self.assertGreater(scored["metrics"]["ndcg_at_5"], 0.0)
        self.assertLess(scored["metrics"]["ndcg_at_5"], 1.0)


if __name__ == "__main__":
    unittest.main()
