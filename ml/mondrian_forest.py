"""Mondrian Forest: Online Random Forest based on Mondrian Processes.

This module implements an online random forest that can grow and split
tree nodes as new data arrives without requiring full retraining. It
uses the Mondrian process for tree construction and provides both
classification and concept drift detection capabilities.

The key feature is that Mondrian Forests are truly incremental - each
new sample can be incorporated into the forest without rebuilding from
scratch, making them ideal for online compression scenarios.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray


class RegimeType(Enum):
    """Classification of data regime types."""

    TEXT = 0
    BINARY = 1
    STRUCTURED_BINARY = 2
    COMPRESSED = 3


@dataclass
class MondrianNode:
    """Node in a Mondrian tree.

    Each node represents a hyper-rectangular region in feature space
    defined by min and max bounds. The node can split on any dimension
    where the range exceeds a threshold determined by the Mondrian process.
    """

    min_bounds: NDArray[np.float32]
    max_bounds: NDArray[np.float32]
    split_dim: int = -1
    split_value: float = 0.0
    left: MondrianNode | None = None
    right: MondrianNode | None = None
    counts: NDArray[np.int64] | None = None
    n_samples: int = 0
    depth: int = 0

    def is_leaf(self) -> bool:
        """Check if node is a leaf."""
        return self.left is None and self.right is None

    def update_bounds(self, x: NDArray[np.float32]) -> None:
        """Update bounds to include point x."""
        self.min_bounds = np.minimum(self.min_bounds, x)
        self.max_bounds = np.maximum(self.max_bounds, x)

    def gap(self, dim: int) -> float:
        """Compute gap along dimension."""
        return float(self.max_bounds[dim] - self.min_bounds[dim])

    def total_gap(self) -> float:
        """Compute total gap across all dimensions."""
        if self.n_samples == 0:
            return 0.0
        return float(np.sum(self.max_bounds - self.min_bounds))


@dataclass
class TreeStats:
    """Statistics for a Mondrian tree."""

    n_samples: int = 0
    n_nodes: int = 1
    error_count: int = 0
    last_error_rate: float = 0.0


class MondrianTree:
    """Single Mondrian tree for online classification.

    The tree grows incrementally using the Mondrian process, which
    determines split locations based on the range of data in each
    dimension. New samples are routed to the appropriate leaf and
    may trigger splits.
    """

    def __init__(
        self,
        n_classes: int = 4,
        feature_dim: int = 41,
        discount_param: float = 10.0,
        max_depth: int = 20,
    ) -> None:
        self.n_classes = n_classes
        self.feature_dim = feature_dim
        self.discount_param = discount_param
        self.max_depth = max_depth

        inf_bounds = np.full(feature_dim, np.inf, dtype=np.float32)
        neg_inf_bounds = np.full(feature_dim, -np.inf, dtype=np.float32)

        self.root = MondrianNode(
            min_bounds=inf_bounds.copy(),
            max_bounds=neg_inf_bounds.copy(),
            counts=np.zeros(n_classes, dtype=np.int64),
        )
        self.stats = TreeStats()

    def _sample_split(self, node: MondrianNode) -> tuple[int, float, float]:
        """Sample a split location using Mondrian process.

        Returns:
            (split_dim, split_value, split_time)
        """
        gaps = node.max_bounds - node.min_bounds
        total_gap = np.sum(gaps)

        if total_gap <= 0:
            return -1, 0.0, np.inf

        split_time = np.random.exponential(1.0 / total_gap)

        probs = gaps / total_gap
        split_dim = np.random.choice(len(gaps), p=probs)

        min_val = node.min_bounds[split_dim]
        max_val = node.max_bounds[split_dim]
        split_value = np.random.uniform(min_val, max_val)

        return int(split_dim), float(split_value), float(split_time)

    def _should_split(
        self,
        node: MondrianNode,
        x: NDArray[np.float32],
        parent_time: float,
    ) -> bool:
        """Determine if we should split before adding sample x."""
        if node.n_samples == 0:
            return False

        if node.depth >= self.max_depth:
            return False

        new_min = np.minimum(node.min_bounds, x)
        new_max = np.maximum(node.max_bounds, x)

        extended_gap = np.sum(new_max - new_min)
        original_gap = np.sum(node.max_bounds - node.min_bounds)

        gap_increase = extended_gap - original_gap

        if gap_increase <= 0:
            return False

        split_time = np.random.exponential(1.0 / gap_increase)

        return split_time < parent_time

    def _create_split(
        self,
        node: MondrianNode,
        split_dim: int,
        split_value: float,
    ) -> None:
        """Create a split at the given dimension and value."""
        node.split_dim = split_dim
        node.split_value = split_value

        left_counts = np.zeros(self.n_classes, dtype=np.int64)
        right_counts = np.zeros(self.n_classes, dtype=np.int64)

        node.left = MondrianNode(
            min_bounds=node.min_bounds.copy(),
            max_bounds=node.max_bounds.copy(),
            counts=left_counts,
            depth=node.depth + 1,
        )
        node.left.max_bounds[split_dim] = split_value

        node.right = MondrianNode(
            min_bounds=node.min_bounds.copy(),
            max_bounds=node.max_bounds.copy(),
            counts=right_counts,
            depth=node.depth + 1,
        )
        node.right.min_bounds[split_dim] = split_value

        self.stats.n_nodes += 2

    def _add_sample(
        self,
        node: MondrianNode,
        x: NDArray[np.float32],
        y: int,
        parent_time: float = 0.0,
    ) -> None:
        """Add a sample to the tree, potentially creating splits."""
        if node.is_leaf():
            if node.counts is None:
                node.counts = np.zeros(self.n_classes, dtype=np.int64)

            if self._should_split(node, x, parent_time):
                split_dim, split_value, split_time = self._sample_split(node)

                if split_dim >= 0:
                    self._create_split(node, split_dim, split_value)

                    if x[split_dim] <= split_value:
                        self._add_sample(node.left, x, y, split_time)
                    else:
                        self._add_sample(node.right, x, y, split_time)
                    return

            node.update_bounds(x)
            node.counts[y] += 1
            node.n_samples += 1
            return

        if x[node.split_dim] <= node.split_value:
            self._add_sample(node.left, x, y, 0.0)
        else:
            self._add_sample(node.right, x, y, 0.0)

    def update(self, x: NDArray[np.float32], y: int) -> None:
        """Update tree with new sample."""
        self._add_sample(self.root, x.astype(np.float32), y)
        self.stats.n_samples += 1

    def _predict_proba(
        self,
        node: MondrianNode,
        x: NDArray[np.float32],
    ) -> NDArray[np.float32]:
        """Compute class probabilities at a node."""
        if node.is_leaf():
            if node.counts is None or node.n_samples == 0:
                return np.full(self.n_classes, 1.0 / self.n_classes, dtype=np.float32)

            discount = math.exp(-self.discount_param * node.depth)
            counts = node.counts.astype(np.float64) + 1.0
            probs = counts / counts.sum()

            prior = np.full(self.n_classes, 1.0 / self.n_classes, dtype=np.float32)
            return (1.0 - discount) * probs.astype(np.float32) + discount * prior

        if x[node.split_dim] <= node.split_value:
            return self._predict_proba(node.left, x)
        else:
            return self._predict_proba(node.right, x)

    def predict_proba(self, x: NDArray[np.float32]) -> NDArray[np.float32]:
        """Predict class probabilities for feature vector x."""
        return self._predict_proba(self.root, x.astype(np.float32))

    def predict(self, x: NDArray[np.float32]) -> int:
        """Predict class for feature vector x."""
        probs = self.predict_proba(x)
        return int(np.argmax(probs))

    def count_nodes(self) -> int:
        """Count total nodes in tree."""
        return self._count_nodes(self.root)

    def _count_nodes(self, node: MondrianNode | None) -> int:
        """Recursively count nodes."""
        if node is None:
            return 0
        return 1 + self._count_nodes(node.left) + self._count_nodes(node.right)

    def reset(self) -> None:
        """Reset tree to initial state."""
        inf_bounds = np.full(self.feature_dim, np.inf, dtype=np.float32)
        neg_inf_bounds = np.full(self.feature_dim, -np.inf, dtype=np.float32)

        self.root = MondrianNode(
            min_bounds=inf_bounds.copy(),
            max_bounds=neg_inf_bounds.copy(),
            counts=np.zeros(self.n_classes, dtype=np.int64),
        )
        self.stats = TreeStats()


class MondrianForest:
    """Online Mondrian Forest for classification and drift detection.

    An ensemble of Mondrian trees that:
    1. Grows incrementally as new data arrives
    2. Detects concept drift via error rate monitoring
    3. Provides regime classification for compression context

    When drift is detected, the forest can reinitialize the worst-performing
    tree to rapidly adapt to the new regime.
    """

    def __init__(
        self,
        n_trees: int = 10,
        n_classes: int = 4,
        feature_dim: int = 41,
        discount_param: float = 10.0,
        max_depth: int = 20,
        drift_threshold: float = 0.15,
        ema_alpha: float = 0.01,
        min_samples_before_drift: int = 100,
    ) -> None:
        self.n_trees = n_trees
        self.n_classes = n_classes
        self.feature_dim = feature_dim
        self.drift_threshold = drift_threshold
        self.ema_alpha = ema_alpha
        self.min_samples_before_drift = min_samples_before_drift

        self.trees: list[MondrianTree] = [
            MondrianTree(
                n_classes=n_classes,
                feature_dim=feature_dim,
                discount_param=discount_param,
                max_depth=max_depth,
            )
            for _ in range(n_trees)
        ]

        self.error_ema: float = 0.0
        self.total_samples: int = 0
        self.error_history: list[float] = []
        self.drift_detected: bool = False

    def update(self, x: NDArray[np.float32], y: int) -> float:
        """Update forest with new sample.

        Args:
            x: Feature vector
            y: True class label

        Returns:
            Current error EMA
        """
        predictions = [tree.predict(x) for tree in self.trees]
        ensemble_pred = max(set(predictions), key=predictions.count)

        error = 1.0 if ensemble_pred != y else 0.0

        self.error_ema = self.ema_alpha * error + (1.0 - self.ema_alpha) * self.error_ema
        self.total_samples += 1
        self.error_history.append(self.error_ema)

        self.drift_detected = (
            self.total_samples >= self.min_samples_before_drift
            and self.error_ema > self.drift_threshold
        )

        for tree in self.trees:
            tree.update(x, y)

        if self.drift_detected:
            self._handle_drift(x, y)

        return self.error_ema

    def _handle_drift(self, x: NDArray[np.float32], y: int) -> None:
        """Handle concept drift by resetting worst tree."""
        tree_errors = []
        for tree in self.trees:
            pred = tree.predict(x)
            err = 1.0 if pred != y else 0.0
            tree_errors.append(err)

        worst_idx = np.argmax(tree_errors)
        self.trees[worst_idx].reset()

    def predict_proba(self, x: NDArray[np.float32]) -> NDArray[np.float32]:
        """Predict class probabilities using ensemble voting."""
        all_probs = np.stack([tree.predict_proba(x) for tree in self.trees])
        return np.mean(all_probs, axis=0).astype(np.float32)

    def predict(self, x: NDArray[np.float32]) -> int:
        """Predict class using ensemble voting."""
        probs = self.predict_proba(x)
        return int(np.argmax(probs))

    def get_regime_vector(self, x: NDArray[np.float32]) -> NDArray[np.float32]:
        """Get regime probability vector for mixer input.

        Returns:
            4-dimensional vector [p(text), p(binary), p(structured_binary), p(compressed)]
        """
        return self.predict_proba(x)

    def get_drift_signal(self) -> tuple[bool, float]:
        """Get current drift detection signal.

        Returns:
            (drift_detected, error_ema)
        """
        return self.drift_detected, self.error_ema

    def reset_drift_signal(self) -> None:
        """Reset drift signal after handling."""
        self.drift_detected = False

    def reset(self) -> None:
        """Reset entire forest."""
        for tree in self.trees:
            tree.reset()
        self.error_ema = 0.0
        self.total_samples = 0
        self.error_history = []
        self.drift_detected = False


class MondrianForestClassifier:
    """Sklearn-compatible wrapper for Mondrian Forest."""

    def __init__(
        self,
        n_trees: int = 10,
        discount_param: float = 10.0,
        max_depth: int = 20,
        drift_threshold: float = 0.15,
    ) -> None:
        self.n_trees = n_trees
        self.discount_param = discount_param
        self.max_depth = max_depth
        self.drift_threshold = drift_threshold
        self.forest: MondrianForest | None = None

    def fit(
        self,
        X: NDArray[np.float32],
        y: NDArray[np.int64],
    ) -> "MondrianForestClassifier":
        """Fit the forest on training data."""
        n_classes = len(np.unique(y))
        feature_dim = X.shape[1]

        self.forest = MondrianForest(
            n_trees=self.n_trees,
            n_classes=n_classes,
            feature_dim=feature_dim,
            discount_param=self.discount_param,
            max_depth=self.max_depth,
            drift_threshold=self.drift_threshold,
        )

        for i in range(len(X)):
            self.forest.update(X[i], int(y[i]))

        return self

    def partial_fit(
        self,
        X: NDArray[np.float32],
        y: NDArray[np.int64],
    ) -> "MondrianForestClassifier":
        """Incrementally fit the forest."""
        if self.forest is None:
            return self.fit(X, y)

        for i in range(len(X)):
            self.forest.update(X[i], int(y[i]))

        return self

    def predict(self, X: NDArray[np.float32]) -> NDArray[np.int64]:
        """Predict classes for samples."""
        if self.forest is None:
            raise RuntimeError("Model not fitted")

        predictions = np.array([self.forest.predict(x) for x in X], dtype=np.int64)
        return predictions

    def predict_proba(self, X: NDArray[np.float32]) -> NDArray[np.float32]:
        """Predict class probabilities."""
        if self.forest is None:
            raise RuntimeError("Model not fitted")

        probs = np.stack([self.forest.predict_proba(x) for x in X])
        return probs

    def score(
        self,
        X: NDArray[np.float32],
        y: NDArray[np.int64],
    ) -> float:
        """Compute accuracy score."""
        predictions = self.predict(X)
        return float(np.mean(predictions == y))


def classify_regime(
    entropy: float,
    text_ratio: float,
    run_density: float,
    unique_ratio: float,
) -> RegimeType:
    """Classify data regime based on features.

    Args:
        entropy: Shannon entropy of data
        text_ratio: Ratio of printable ASCII
        run_density: Density of runs
        unique_ratio: Ratio of unique bytes

    Returns:
        Classified regime type
    """
    max_entropy = math.log2(256)
    entropy_ratio = entropy / max_entropy if max_entropy > 0 else 0.0

    if entropy_ratio > 0.95 and unique_ratio > 0.9:
        return RegimeType.COMPRESSED

    if text_ratio > 0.8:
        return RegimeType.TEXT

    if text_ratio < 0.2 and entropy_ratio < 0.7:
        return RegimeType.STRUCTURED_BINARY

    return RegimeType.BINARY


def regime_to_label(regime: RegimeType) -> int:
    """Convert regime enum to label."""
    return regime.value


def label_to_regime(label: int) -> RegimeType:
    """Convert label to regime enum."""
    return RegimeType(label)
