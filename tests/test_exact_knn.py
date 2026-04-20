from __future__ import annotations

import unittest

import numpy as np

from src.evaluation import compute_recall_at_k
from src.exact_knn import compute_exact_neighbors, recall_at_k


class ExactKnnTests(unittest.TestCase):
    def test_compute_exact_neighbors_shapes_and_types(self) -> None:
        base = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        query = np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32)

        result = compute_exact_neighbors(base_vectors=base, query_vectors=query, k=2)

        self.assertEqual(result.indices.shape, (2, 2))
        self.assertEqual(result.distances.shape, (2, 2))
        self.assertEqual(result.indices.dtype, np.int64)
        self.assertEqual(result.distances.dtype, np.float32)
        self.assertEqual(int(result.indices[0, 0]), 0)

    def test_recall_wrapper_matches_shared_metric(self) -> None:
        predicted = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int64)
        ground_truth = np.array([[1, 9, 8], [4, 7, 6]], dtype=np.int64)

        self.assertAlmostEqual(
            recall_at_k(predicted, ground_truth, 3),
            compute_recall_at_k(predicted, ground_truth, 3),
        )

    def test_invalid_k_raises(self) -> None:
        base = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float32)
        query = np.array([[0.0, 0.0]], dtype=np.float32)

        with self.assertRaises(ValueError):
            compute_exact_neighbors(base_vectors=base, query_vectors=query, k=0)


if __name__ == "__main__":
    unittest.main()