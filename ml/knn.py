"""K-Nearest Neighbors model with VP-tree for efficient nearest neighbor search.

This module implements a KNN classifier specifically designed for compression
probability prediction. It uses a VP-tree (Vantage Point tree) for O(log n)
nearest neighbor queries in high-dimensional feature space.

The model maintains a sliding window of recent (feature_vector, next_byte)
training examples and predicts probability distributions over the next byte
based on frequency-weighted voting among K nearest neighbors.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray


@dataclass
class VPNode:
    """Node in a Vantage Point tree.

    Each node stores a vantage point and a threshold distance. Points
    with distance <= threshold are in the left subtree, others in right.
    """

    vantage_idx: int = -1
    threshold: float = 0.0
    left: VPNode | None = None
    right: VPNode | None = None
    indices: list[int] = field(default_factory=list)


class VPTree:
    """Vantage Point tree for efficient nearest neighbor search.

    VP-trees work well in high-dimensional spaces because they use
    distance-based splits rather than axis-aligned splits like k-d trees.

    The tree is rebuilt lazily to amortize construction cost over
    multiple insertions.
    """

    def __init__(self, distance_func: str = "euclidean") -> None:
        self.root: VPNode | None = None
        self.distance_func = distance_func
        self.points: list[NDArray[np.float32]] = []
        self.needs_rebuild: bool = False
        self.inserts_since_rebuild: int = 0
        self.rebuild_interval: int = 256

    def _distance(
        self,
        a: NDArray[np.float32],
        b: NDArray[np.float32],
    ) -> float:
        """Compute distance between two points."""
        if self.distance_func == "euclidean":
            diff = a - b
            return float(np.sqrt(np.dot(diff, diff)))
        elif self.distance_func == "manhattan":
            return float(np.sum(np.abs(a - b)))
        else:
            diff = a - b
            return float(np.sqrt(np.dot(diff, diff)))

    def _select_vantage(self, indices: list[int]) -> int:
        """Select vantage point using random sampling."""
        if len(indices) <= 1:
            return indices[0] if indices else 0

        sample_size = min(5, len(indices))
        sample_indices = np.random.choice(indices, size=sample_size, replace=False)

        best_vantage = sample_indices[0]
        best_spread = -1.0

        for vantage_idx in sample_indices:
            distances = [
                self._distance(self.points[vantage_idx], self.points[i])
                for i in indices
                if i != vantage_idx
            ]

            if distances:
                spread = float(np.std(distances)) if len(distances) > 1 else 0.0
                if spread > best_spread:
                    best_spread = spread
                    best_vantage = vantage_idx

        return best_vantage

    def _build(self, indices: list[int]) -> VPNode | None:
        """Recursively build VP-tree."""
        if not indices:
            return None

        if len(indices) == 1:
            return VPNode(indices=indices)

        vantage_idx = self._select_vantage(indices)
        remaining = [i for i in indices if i != vantage_idx]

        if not remaining:
            return VPNode(vantage_idx=vantage_idx, indices=[vantage_idx])

        distances = [
            (i, self._distance(self.points[vantage_idx], self.points[i]))
            for i in remaining
        ]
        distances.sort(key=lambda x: x[1])

        median_idx = len(distances) // 2
        threshold = distances[median_idx][1]

        left_indices = [d[0] for d in distances[:median_idx]]
        right_indices = [d[0] for d in distances[median_idx:]]

        return VPNode(
            vantage_idx=vantage_idx,
            threshold=threshold,
            left=self._build(left_indices),
            right=self._build(right_indices),
        )

    def build(self) -> None:
        """Build VP-tree from current points."""
        if not self.points:
            self.root = None
            return

        indices = list(range(len(self.points)))
        self.root = self._build(indices)
        self.needs_rebuild = False
        self.inserts_since_rebuild = 0

    def insert(self, point: NDArray[np.float32]) -> int:
        """Insert a point into the tree.

        Returns the index of the inserted point.
        """
        idx = len(self.points)
        self.points.append(point)
        self.inserts_since_rebuild += 1

        if self.inserts_since_rebuild >= self.rebuild_interval:
            self.needs_rebuild = True

        return idx

    def _search_knn(
        self,
        query: NDArray[np.float32],
        node: VPNode | None,
        k: int,
        heap: list[tuple[float, int]],
    ) -> None:
        """Recursively search for k nearest neighbors."""
        if node is None:
            return

        if node.vantage_idx >= 0 and node.vantage_idx < len(self.points):
            dist = self._distance(query, self.points[node.vantage_idx])

            if len(heap) < k:
                heap.append((dist, node.vantage_idx))
                heap.sort(key=lambda x: -x[0])
            elif dist < heap[0][0]:
                heap[0] = (dist, node.vantage_idx)
                heap.sort(key=lambda x: -x[0])

            tau = heap[0][0] if heap else float("inf")

            if node.left is None and node.right is None:
                for idx in node.indices:
                    if idx != node.vantage_idx and idx < len(self.points):
                        d = self._distance(query, self.points[idx])
                        if len(heap) < k:
                            heap.append((d, idx))
                            heap.sort(key=lambda x: -x[0])
                        elif d < heap[0][0]:
                            heap[0] = (d, idx)
                            heap.sort(key=lambda x: -x[0])
                return

            if dist < node.threshold:
                self._search_knn(query, node.left, k, heap)
                if len(heap) < k or node.threshold - dist <= heap[0][0]:
                    self._search_knn(query, node.right, k, heap)
            else:
                self._search_knn(query, node.right, k, heap)
                if len(heap) < k or dist - node.threshold <= heap[0][0]:
                    self._search_knn(query, node.left, k, heap)

    def query_knn(
        self,
        query: NDArray[np.float32],
        k: int,
    ) -> list[tuple[float, int]]:
        """Find k nearest neighbors to query point.

        Returns list of (distance, index) tuples sorted by distance.
        """
        if self.needs_rebuild:
            self.build()

        if self.root is None:
            return []

        heap: list[tuple[float, int]] = []
        self._search_knn(query, self.root, k, heap)
        heap.sort(key=lambda x: x[0])
        return heap

    def remove_oldest(self) -> None:
        """Remove the oldest point (index 0) and mark tree for rebuild."""
        if self.points:
            self.points.pop(0)
            self.needs_rebuild = True
            self.inserts_since_rebuild = 0

    def __len__(self) -> int:
        return len(self.points)


class KNNBytePredictor:
    """KNN-based byte prediction model for compression.

    Maintains a sliding window of (feature_vector, observed_byte) examples
    and predicts probability distributions over next byte values based
    on K-nearest neighbor voting.

    Features:
    - VP-tree for O(log n) nearest neighbor queries
    - FIFO sliding window with configurable size
    - Frequency-weighted probability estimation
    - Adaptive K based on entropy
    """

    def __init__(
        self,
        window_size: int = 4096,
        k: int = 16,
        feature_dim: int = 41,
        adaptive_k: bool = True,
        min_k: int = 4,
        max_k: int = 32,
        epsilon: float = 1e-6,
    ) -> None:
        self.window_size = window_size
        self.k = k
        self.feature_dim = feature_dim
        self.adaptive_k = adaptive_k
        self.min_k = min_k
        self.max_k = max_k
        self.epsilon = epsilon

        self.vp_tree = VPTree(distance_func="euclidean")
        self.byte_labels: list[int] = []
        self.entropy_history: list[float] = []

    def _compute_adaptive_k(self, local_entropy: float | None = None) -> int:
        """Compute adaptive K based on local entropy."""
        if not self.adaptive_k:
            return self.k

        if local_entropy is None:
            return self.k

        max_entropy = math.log2(256)
        entropy_ratio = local_entropy / max_entropy if max_entropy > 0 else 0.0

        k_range = self.max_k - self.min_k
        adjusted_k = self.min_k + int(k_range * (1.0 - entropy_ratio))

        return max(self.min_k, min(self.max_k, adjusted_k))

    def update(self, feature_vector: NDArray[np.float32], observed_byte: int) -> None:
        """Update model with new observation.

        Args:
            feature_vector: Feature vector for current position
            observed_byte: The byte that was observed
        """
        self.vp_tree.insert(feature_vector.astype(np.float32))
        self.byte_labels.append(observed_byte)

        while len(self.byte_labels) > self.window_size:
            self.vp_tree.remove_oldest()
            self.byte_labels.pop(0)

    def predict(
        self,
        feature_vector: NDArray[np.float32],
        local_entropy: float | None = None,
    ) -> NDArray[np.float32]:
        """Predict probability distribution over next byte.

        Uses frequency-weighted voting among K nearest neighbors.

        Args:
            feature_vector: Feature vector for current position
            local_entropy: Optional local entropy for adaptive K

        Returns:
            Probability distribution over 256 byte values
        """
        if len(self.vp_tree) == 0:
            return np.full(256, 1.0 / 256, dtype=np.float32)

        k = self._compute_adaptive_k(local_entropy)
        neighbors = self.vp_tree.query_knn(feature_vector.astype(np.float32), k)

        if not neighbors:
            return np.full(256, 1.0 / 256, dtype=np.float32)

        weights: dict[int, float] = defaultdict(float)
        total_weight = 0.0

        for dist, idx in neighbors:
            if idx < len(self.byte_labels):
                byte_val = self.byte_labels[idx]
                weight = 1.0 / (dist + self.epsilon)
                weights[byte_val] += weight
                total_weight += weight

        if total_weight == 0:
            return np.full(256, 1.0 / 256, dtype=np.float32)

        probs = np.full(256, self.epsilon, dtype=np.float32)
        for byte_val, weight in weights.items():
            probs[byte_val] = weight / total_weight

        probs = probs / probs.sum()

        return probs

    def predict_logits(
        self,
        feature_vector: NDArray[np.float32],
        local_entropy: float | None = None,
    ) -> NDArray[np.float32]:
        """Predict logit-stretched probability distribution.

        Converts probabilities to log-odds (logit) form for compatibility
        with the Gated MLP Mixer.

        Args:
            feature_vector: Feature vector for current position
            local_entropy: Optional local entropy for adaptive K

        Returns:
            Logit-stretched distribution over 256 byte values
        """
        probs = self.predict(feature_vector, local_entropy)

        probs = np.clip(probs, self.epsilon, 1.0 - self.epsilon)
        logits = np.log(probs / (1.0 - probs))

        return logits.astype(np.float32)

    def __len__(self) -> int:
        return len(self.byte_labels)

    def reset(self) -> None:
        """Reset the model state."""
        self.vp_tree = VPTree(distance_func="euclidean")
        self.byte_labels = []
        self.entropy_history = []


class BatchKNNBytePredictor:
    """Batch version of KNN predictor for training."""

    def __init__(
        self,
        window_size: int = 4096,
        k: int = 16,
        feature_dim: int = 41,
    ) -> None:
        self.predictor = KNNBytePredictor(
            window_size=window_size,
            k=k,
            feature_dim=feature_dim,
        )

    def fit(
        self,
        feature_vectors: NDArray[np.float32],
        byte_labels: NDArray[np.int64],
    ) -> None:
        """Fit the model on a batch of data."""
        for i in range(len(feature_vectors)):
            self.predictor.update(feature_vectors[i], int(byte_labels[i]))

    def predict_batch(
        self,
        feature_vectors: NDArray[np.float32],
    ) -> NDArray[np.float32]:
        """Predict probabilities for a batch of feature vectors."""
        probs = []
        for fv in feature_vectors:
            p = self.predictor.predict(fv)
            probs.append(p)
        return np.stack(probs)

    def score(
        self,
        feature_vectors: NDArray[np.float32],
        byte_labels: NDArray[np.int64],
    ) -> float:
        """Compute accuracy on a batch."""
        probs = self.predict_batch(feature_vectors)
        predictions = np.argmax(probs, axis=1)
        return float(np.mean(predictions == byte_labels))


def compute_cross_entropy_loss(
    probs: NDArray[np.float32],
    true_byte: int,
    epsilon: float = 1e-10,
) -> float:
    """Compute cross-entropy loss for a single prediction."""
    prob = max(probs[true_byte], epsilon)
    return -math.log(prob)
