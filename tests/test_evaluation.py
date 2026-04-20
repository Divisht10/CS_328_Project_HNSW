from __future__ import annotations

import unittest

import numpy as np

from src.evaluation import compute_recall_at_k, summarize_metrics


class EvaluationTests(unittest.TestCase):
    def test_compute_recall_at_k_perfect_match(self) -> None:
        predicted = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int64)
        ground_truth = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int64)
        self.assertAlmostEqual(compute_recall_at_k(predicted, ground_truth, k=3), 1.0)

    def test_compute_recall_at_k_partial_match(self) -> None:
        predicted = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int64)
        ground_truth = np.array([[1, 9, 8], [4, 7, 6]], dtype=np.int64)
        self.assertAlmostEqual(compute_recall_at_k(predicted, ground_truth, k=3), 0.5)

    def test_summarize_metrics_preserves_integer_memory(self) -> None:
        predicted = np.array([[1, 2], [3, 4]], dtype=np.int64)
        ground_truth = np.array([[1, 2], [3, 4]], dtype=np.int64)

        result = summarize_metrics(
            predicted=predicted,
            ground_truth=ground_truth,
            query_time_seconds=0.2,
            num_queries=10,
            build_time_seconds=1.5,
            memory_bytes=321,
            k=2,
        )
        payload = result.to_dict()

        self.assertEqual(payload["memory_bytes"], 321)
        self.assertIsInstance(payload["memory_bytes"], int)
        self.assertAlmostEqual(payload["latency_ms"], 20.0)
        self.assertAlmostEqual(payload["recall"], 1.0)


if __name__ == "__main__":
    unittest.main()