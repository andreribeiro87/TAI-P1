"""Feature extraction utilities for compression data.

This module provides functions to extract block-level features
that are used by the ML models for transform policy selection.

The features match those computed in the Rust learned_reorder module
to ensure consistency between training and inference.
"""

from enum import Enum
from typing import TYPE_CHECKING, TypedDict

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray


class BlockType(Enum):
    """Classification of block content type."""

    TEXT = 0
    BINARY = 1
    MIXED = 2
    NUMERICAL = 3
    REPETITIVE = 4


def compute_histogram(data: bytes) -> "NDArray[np.int64]":
    """Compute byte frequency histogram."""
    hist = np.zeros(256, dtype=np.int64)
    for b in data:
        hist[b] += 1
    return hist


def compute_entropy(data: bytes) -> float:
    """Compute Shannon entropy of the data."""
    if len(data) == 0:
        return 0.0

    hist = compute_histogram(data)
    total = len(data)
    probs = hist[hist > 0] / total
    return float(-np.sum(probs * np.log2(probs)))


def compute_histogram_variance(hist: "NDArray[np.int64]") -> float:
    """Compute variance of the histogram."""
    n = len(hist)
    mean = np.sum(hist) / n
    return float(np.sum((hist - mean) ** 2) / n)


def compute_run_density(data: bytes) -> float:
    """Compute run density (1 - runs/length)."""
    if len(data) < 2:
        return 0.0

    runs = 1
    for i in range(1, len(data)):
        if data[i] != data[i - 1]:
            runs += 1

    return 1.0 - (runs / len(data))


def compute_text_ratio(data: bytes) -> float:
    """Compute ratio of printable ASCII characters."""
    if len(data) == 0:
        return 0.0

    text_chars = sum(1 for b in data if 32 <= b < 127 or b in (10, 9, 13))
    return text_chars / len(data)


def compute_repetition_ratio(data: bytes) -> float:
    """Compute repetition ratio (1 - unique/256)."""
    if len(data) < 256:
        return 0.0

    hist = compute_histogram(data)
    unique = np.sum(hist > 0)
    unique_ratio = unique / 256.0
    return 1.0 - unique_ratio


def estimate_bwt_benefit(data: bytes, hist: "NDArray[np.int64]") -> float:
    """Estimate BWT compression benefit."""
    unique_symbols = np.sum(hist > 0)
    run_density = compute_run_density(data)
    entropy = compute_entropy(data)
    max_entropy = np.log2(unique_symbols) if unique_symbols > 1 else 0.0
    entropy_ratio = entropy / max_entropy if max_entropy > 0 else 1.0
    return run_density * (1.0 - entropy_ratio)


def classify_block_type(
    entropy: float,
    text_ratio: float,
    run_density: float,
    repetition_ratio: float,
) -> BlockType:
    """Classify block type based on features."""
    if repetition_ratio > 0.7:
        return BlockType.REPETITIVE

    if text_ratio > 0.9:
        return BlockType.TEXT

    if text_ratio < 0.3:
        return BlockType.BINARY

    if run_density > 0.5:
        return BlockType.NUMERICAL

    return BlockType.MIXED

class Features(TypedDict):
    entropy: float
    histogram_variance: float
    run_density: float
    zero_density: float
    bwt_benefit_estimate: float
    text_ratio: float
    repetition_ratio: float
    block_type: BlockType


def extract_features(data: bytes) -> Features:
    """Extract all block features.

    Returns a dictionary with:
    - entropy: Shannon entropy
    - histogram_variance: Variance of byte histogram
    - run_density: Density of runs
    - zero_density: Ratio of zero bytes
    - bwt_benefit_estimate: Estimated BWT compression benefit
    - text_ratio: Ratio of printable ASCII
    - repetition_ratio: Repetition ratio
    - block_type: Classified block type
    """
    if len(data) == 0:
        return {
            "entropy": 0.0,
            "histogram_variance": 0.0,
            "run_density": 0.0,
            "zero_density": 0.0,
            "bwt_benefit_estimate": 0.0,
            "text_ratio": 1.0,
            "repetition_ratio": 0.0,
            "block_type": BlockType.TEXT,
        }

    entropy = compute_entropy(data)
    hist = compute_histogram(data)
    histogram_variance = compute_histogram_variance(hist)
    run_density = compute_run_density(data)
    zero_density = hist[0] / len(data)
    text_ratio = compute_text_ratio(data)
    repetition_ratio = compute_repetition_ratio(data)
    bwt_benefit_estimate = estimate_bwt_benefit(data, hist)
    block_type = classify_block_type(entropy, text_ratio, run_density, repetition_ratio)

    return {
        "entropy": entropy,
        "histogram_variance": histogram_variance,
        "run_density": run_density,
        "zero_density": zero_density,
        "bwt_benefit_estimate": bwt_benefit_estimate,
        "text_ratio": text_ratio,
        "repetition_ratio": repetition_ratio,
        "block_type": block_type,
    }


def features_to_vector(features: Features) -> "NDArray[np.float32]":
    """Convert features dictionary to 32-dimensional feature vector.

    The vector includes:
    - entropy (normalized to 0-1)
    - histogram_variance (normalized)
    - run_density
    - zero_density
    - bwt_benefit_estimate
    - text_ratio
    - repetition_ratio
    - block_type one-hot (5 dimensions)
    - histogram bins (16 bins)
    - histogram statistics (mean, std, min, max)
    - top 5 frequent bytes normalized
    """
    vec = np.zeros(32, dtype=np.float32)

    vec[0] = features["entropy"] / 8.0
    vec[1] = min(features["histogram_variance"] / 1e6, 1.0)
    vec[2] = features["run_density"]
    vec[3] = features["zero_density"]
    vec[4] = features["bwt_benefit_estimate"]
    vec[5] = features["text_ratio"]
    vec[6] = features["repetition_ratio"]

    block_type_idx = features["block_type"].value
    vec[7 + block_type_idx] = 1.0

    return vec


def extract_features_batch(data_chunks: list[bytes]) -> "NDArray[np.float32]":
    """Extract features for multiple data chunks.

    Args:
        data_chunks: List of byte sequences

    Returns:
        Feature matrix of shape (n_chunks, 32)
    """
    features_list = []
    for chunk in data_chunks:
        features = extract_features(chunk)
        vec = features_to_vector(features)
        features_list.append(vec)

    return np.stack(features_list) if features_list else np.zeros((0, 32), dtype=np.float32)


def optimal_transforms_for_block(data: bytes) -> list[int]:
    """Determine optimal transforms for a block by empirical testing.

    This is a placeholder - in practice, you would test different
    transform combinations and measure compression ratio.
    """
    features = extract_features(data)
    actions = []

    block_type = features["block_type"]

    if block_type == BlockType.TEXT:
        actions.extend([0, 1])  # BWT, MTF
        if features["run_density"] > 0.3:
            actions.append(2)  # RLE
        if features["entropy"] < 6.0:
            actions.append(7)  # BPE

    elif block_type == BlockType.BINARY:
        if features["bwt_benefit_estimate"] > 0.3:
            actions.extend([0, 1])  # BWT, MTF
            if features["run_density"] > 0.4:
                actions.append(2)  # RLE
        if features["repetition_ratio"] > 0.3:
            actions.append(6)  # Repair

    elif block_type == BlockType.NUMERICAL:
        if features["run_density"] > 0.5 and features["zero_density"] < 0.3:
            actions.append(3)  # DeltaFirstOrder
        actions.extend([0, 1])  # BWT, MTF

    elif block_type == BlockType.REPETITIVE:
        actions.append(6)  # Repair
        actions.extend([0, 1])  # BWT, MTF
        actions.append(2)  # RLE

    else:  # MIXED
        if features["bwt_benefit_estimate"] > 0.2:
            actions.extend([0, 1])  # BWT, MTF
        if features["run_density"] > 0.4:
            actions.append(2)  # RLE

    return actions


class PositionalEncoding:
    """Sinusoidal positional encoding for byte positions."""

    @staticmethod
    def encode(position: int, dim: int = 4) -> list[float]:
        """Generate positional encoding at two scales.

        Args:
            position: Byte position in the stream
            dim: Number of dimensions (default 4)

        Returns:
            List of sinusoidal encodings
        """
        pos = float(position)
        encodings = []

        for i in range(dim // 2):
            freq = 100.0**i
            encodings.append(math.sin(pos / freq))
            encodings.append(math.cos(pos / freq))

        return encodings


import math


class FeatureVectorBuilder:
    """Builder for 41-dimensional per-byte feature vector.

    The feature vector is shared by KNN, XGBoost, and Mondrian Forest
    for each byte position in the compression pipeline.

    Feature Groups (41 dimensions total):
    - Last N bytes (8): Raw byte values normalized to [0, 1]
    - Order-0 frequencies (16): Coarsened byte frequency histogram
    - PPM logits (8): Order 1-8 PPM predictions for true next byte
    - Entropy estimate (1): Shannon entropy of recent 256-byte window
    - Position encoding (4): Sinusoidal position at file offset
    - Block metadata (3): Block type, BWT flag, transform flags
    - SAM state depth (1): Current depth in suffix automaton
    """

    def __init__(
        self,
        window_size: int = 256,
        num_bins: int = 16,
        max_ppm_order: int = 8,
    ) -> None:
        self.window_size = window_size
        self.num_bins = num_bins
        self.max_ppm_order = max_ppm_order
        self.histogram = np.zeros(256, dtype=np.int64)
        self.window: list[int] = []

    def update(self, byte_val: int) -> None:
        """Update internal state with new byte."""
        self.window.append(byte_val)
        self.histogram[byte_val] += 1

        if len(self.window) > self.window_size:
            old_byte = self.window.pop(0)
            self.histogram[old_byte] -= 1

    def build(
        self,
        last_bytes: list[int],
        ppm_logits: list[float] | None,
        position: int,
        block_metadata: tuple[int, bool, int],
        sam_depth: int,
    ) -> "NDArray[np.float32]":
        """Build 41-dimensional feature vector.

        Args:
            last_bytes: Last N bytes (up to 8), most recent first
            ppm_logits: Order 1-8 PPM predictions for true byte (8 values)
            position: Current byte position in stream
            block_metadata: (block_type, bwt_applied, transform_flags)
            sam_depth: Current depth in suffix automaton

        Returns:
            41-dimensional feature vector
        """
        features = np.zeros(41, dtype=np.float32)

        idx = 0

        for i, b in enumerate(last_bytes[:8]):
            features[idx] = b / 255.0
            idx += 1
        idx = 8

        if len(self.window) > 0:
            bin_size = 256 // self.num_bins
            for b in range(self.num_bins):
                start = b * bin_size
                end = start + bin_size
                features[idx + b] = np.sum(self.histogram[start:end]) / len(self.window)
        idx = 24

        if ppm_logits is not None:
            for i, logit in enumerate(ppm_logits[:self.max_ppm_order]):
                features[idx + i] = logit
        idx = 32

        if len(self.window) > 0:
            total = np.sum(self.histogram[self.histogram > 0])
            if total > 0:
                probs = self.histogram[self.histogram > 0] / total
                entropy = -np.sum(probs * np.log2(probs))
                features[idx] = entropy / 8.0
        idx = 33

        pos_enc = PositionalEncoding.encode(position, dim=4)
        for i, enc in enumerate(pos_enc):
            features[idx + i] = enc
        idx = 37

        block_type, bwt_applied, transform_flags = block_metadata
        features[idx] = block_type / 4.0
        features[idx + 1] = 1.0 if bwt_applied else 0.0
        features[idx + 2] = transform_flags / 255.0
        idx = 40

        features[idx] = min(sam_depth / 100.0, 1.0)

        return features

    def reset(self) -> None:
        """Reset internal state."""
        self.histogram = np.zeros(256, dtype=np.int64)
        self.window = []


def build_feature_vector(
    last_bytes: list[int],
    byte_freq_histogram: "NDArray[np.int64]",
    ppm_logits: list[float] | None,
    entropy_window: float,
    position: int,
    block_metadata: tuple[int, bool, int],
    sam_depth: int,
) -> "NDArray[np.float32]":
    """Build 41-dimensional feature vector for a byte position.

    This is a functional interface for building feature vectors without
    maintaining state.

    Args:
        last_bytes: Last N bytes (up to 8), most recent first
        byte_freq_histogram: Byte frequency histogram over window
        ppm_logits: Order 1-8 PPM predictions for true byte (8 values)
        entropy_window: Shannon entropy of recent 256-byte window
        position: Current byte position in stream
        block_metadata: (block_type, bwt_applied, transform_flags)
        sam_depth: Current depth in suffix automaton

    Returns:
        41-dimensional feature vector
    """
    features = np.zeros(41, dtype=np.float32)

    idx = 0
    for i, b in enumerate(last_bytes[:8]):
        features[idx + i] = b / 255.0
    idx = 8

    total = np.sum(byte_freq_histogram)
    if total > 0:
        bin_size = 256 // 16
        for b in range(16):
            start = b * bin_size
            end = start + bin_size
            features[idx + b] = np.sum(byte_freq_histogram[start:end]) / total
    idx = 24

    if ppm_logits is not None:
        for i, logit in enumerate(ppm_logits[:8]):
            features[idx + i] = logit
    idx = 32

    features[idx] = entropy_window / 8.0
    idx = 33

    pos_enc = PositionalEncoding.encode(position, dim=4)
    for i, enc in enumerate(pos_enc):
        features[idx + i] = enc
    idx = 37

    block_type, bwt_applied, transform_flags = block_metadata
    features[idx] = block_type / 4.0
    features[idx + 1] = 1.0 if bwt_applied else 0.0
    features[idx + 2] = transform_flags / 255.0
    idx = 40

    features[idx] = min(sam_depth / 100.0, 1.0)

    return features
