from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.dataset_loader import compute_ground_truth
from src.evaluation import compute_recall_at_k


@dataclass
class ExactKNNResult:
    distances: np.ndarray
    indices: np.ndarray


def compute_exact_neighbors(
    base_vectors: np.ndarray,
    query_vectors: np.ndarray,
    k: int = 10,
    metric: str = "euclidean",
) -> ExactKNNResult:
    """Run brute-force nearest-neighbor search for ground truth."""
    distances, indices = compute_ground_truth(
        base_vectors=base_vectors,
        query_vectors=query_vectors,
        k=k,
        metric=metric,
        save_path=None,
    )
    return ExactKNNResult(
        distances=distances.astype(np.float32, copy=False),
        indices=indices.astype(np.int64, copy=False),
    )


def recall_at_k(predicted: np.ndarray, ground_truth: np.ndarray, k: int) -> float:
    """Compute average Recall@k over all queries."""
    return compute_recall_at_k(predicted=predicted, ground_truth=ground_truth, k=k)
