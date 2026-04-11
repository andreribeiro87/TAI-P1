"""Feature extraction utilities for compression data.

This module provides functions to extract block-level features
that are used by the ML models for transform policy selection.

The features match those computed in the Rust learned_reorder module
to ensure consistency between training and inference.
"""

from enum import Enum
from typing import TYPE_CHECKING, TypedDict

import numpy as np

try:
    import tai_p1_py

    RUST_BINDINGS_AVAILABLE = True
except ImportError:
    tai_p1_py = None
    RUST_BINDINGS_AVAILABLE = False

if TYPE_CHECKING:
    from numpy.typing import NDArray


REORDER_INPUT_DIM: int = 38

XGB_REORDER_INPUT_DIM: int = 48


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


def compute_h1_entropy(data: bytes) -> float:
    if len(data) < 2:
        return 0.0
    arr = np.frombuffer(data, dtype=np.uint8)
    n = len(arr) - 1
    bigram_counts = np.zeros((256, 256), dtype=np.int64)
    np.add.at(bigram_counts, (arr[:-1], arr[1:]), 1)
    joint_probs = bigram_counts.ravel().astype(np.float64) / n
    joint_probs = joint_probs[joint_probs > 0]
    h_joint = float(-np.sum(joint_probs * np.log2(joint_probs)))
    context_probs = bigram_counts.sum(axis=1).astype(np.float64) / n
    context_probs = context_probs[context_probs > 0]
    h_context = float(-np.sum(context_probs * np.log2(context_probs)))
    return h_joint - h_context


def compute_h2_entropy(data: bytes) -> float:
    if len(data) < 3:
        return 0.0
    from collections import Counter

    arr = np.frombuffer(data, dtype=np.uint8)
    n_trigrams = len(arr) - 2
    n_bigrams = len(arr) - 1
    trigram_counts: Counter[tuple[int, int, int]] = Counter()
    bigram_counts: Counter[tuple[int, int]] = Counter()
    for i in range(n_trigrams):
        trigram_counts[(int(arr[i]), int(arr[i + 1]), int(arr[i + 2]))] += 1
    for i in range(n_bigrams):
        bigram_counts[(int(arr[i]), int(arr[i + 1]))] += 1
    h_trigram = 0.0
    for count in trigram_counts.values():
        p = count / n_trigrams
        h_trigram -= p * np.log2(p)
    h_bigram = 0.0
    for count in bigram_counts.values():
        p = count / n_bigrams
        h_bigram -= p * np.log2(p)
    return h_trigram - h_bigram


def _compute_lz_features(data: bytes, window: int = 4096, min_match: int = 3) -> tuple[float, float]:
    n = len(data)
    if n < min_match:
        return 0.0, 0.0

    matched_bytes = 0
    total_match_length = 0
    match_count = 0
    pos = 0

    while pos < n:
        best_length = 0
        search_start = max(0, pos - window)

        for j in range(search_start, pos):
            length = 0
            while pos + length < n and length < 258 and data[j + length] == data[pos + length]:
                length += 1
                if j + length >= pos:
                    break

            if length > best_length:
                best_length = length

        if best_length >= min_match:
            matched_bytes += best_length
            total_match_length += best_length
            match_count += 1
            pos += best_length
        else:
            pos += 1

    lz_match_ratio = matched_bytes / n
    mean_match_length = min((total_match_length / match_count) / 256.0, 1.0) if match_count > 0 else 0.0
    return lz_match_ratio, mean_match_length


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


def extract_reorder_feature_vector(data: bytes) -> "NDArray[np.float32]":
    """Extract the 34-dimensional reorder-MLP feature vector.

    This matches the Rust runtime feature layout used by
    `transformation::learned_reorder::extract_mlp_features`.

    Features 0-31 are the original block statistics.
    Feature 32 is H1 (bigram conditional entropy) / 8.0.
    Feature 33 is H2 (trigram conditional entropy) / 8.0.
    Features 34-35 are entropy ratios (H1/H0, H2/H1).
    Features 36-37 are LZ77 match features (match ratio, mean match length).
    """
    if RUST_BINDINGS_AVAILABLE and hasattr(tai_p1_py, "compute_mlp_features"):
        return np.asarray(tai_p1_py.compute_mlp_features(data), dtype=np.float32)

    feat = np.zeros(REORDER_INPUT_DIM, dtype=np.float32)
    if not data:
        return feat

    n = float(len(data))
    hist = compute_histogram(data).astype(np.float64)
    probs = hist[hist > 0] / n
    entropy = float(-np.sum(probs * np.log2(probs))) if len(probs) else 0.0
    feat[0] = entropy / 8.0

    run_bytes = 0
    longest_run = 0
    num_runs = 0
    index = 0
    while index < len(data):
        end = index + 1
        while end < len(data) and data[end] == data[index]:
            end += 1
        run_length = end - index
        if run_length >= 2:
            run_bytes += run_length
        longest_run = max(longest_run, run_length)
        num_runs += 1
        index = end

    feat[1] = run_bytes / n

    mean = len(data) / 256.0
    variance = float(np.sum((hist - mean) ** 2) / 256.0)
    feat[2] = min(np.sqrt(variance) / len(data), 1.0)

    sample_step = max(len(data) // 1024, 1)
    bigram_hist = np.zeros(256, dtype=np.float64)
    for idx in range(0, max(len(data) - 1, 0), sample_step):
        bigram_hist[data[idx]] += 1.0
    bmean = float(np.sum(bigram_hist) / 256.0)
    bvar = float(np.sum((bigram_hist - bmean) ** 2) / 256.0)
    feat[3] = min(np.sqrt(bvar) / (len(data) / sample_step), 1.0)

    ascii_ratio = compute_text_ratio(data)
    feat[4] = ascii_ratio

    unique = int(np.count_nonzero(hist))
    max_entropy = np.log2(unique) if unique > 0 else 0.0
    entropy_ratio = entropy / max_entropy if max_entropy > 0 else 1.0
    feat[5] = feat[1] * (1.0 - entropy_ratio)

    feat[6] = hist[0] / n
    feat[7] = sum(1 for b in data if b >= 128) / n
    feat[8] = unique / 256.0
    feat[9] = 1.0 - feat[8]
    feat[10] = data[0] / 255.0
    feat[11] = data[-1] / 255.0

    for bin_idx in range(4):
        start = bin_idx * 64
        end = (bin_idx + 1) * 64
        feat[12 + bin_idx] = float(np.sum(hist[start:end]) / n)

    for bin_idx in range(8):
        start = bin_idx * 32
        end = (bin_idx + 1) * 32
        feat[16 + bin_idx] = float(np.sum(hist[start:end]) / n)

    feat[24] = min(longest_run / n, 1.0)
    feat[25] = unique / 256.0

    byte_values = np.frombuffer(data, dtype=np.uint8).astype(np.float32)
    byte_mean = float(np.mean(byte_values))
    byte_std = float(np.std(byte_values))
    feat[26] = byte_mean / 255.0
    feat[27] = min(byte_std / 255.0, 1.0)
    feat[28] = float(np.min(byte_values) / 255.0)
    feat[29] = float(np.max(byte_values) / 255.0)
    feat[30] = min(np.log2(n) / 25.0, 1.0)
    feat[31] = num_runs / n

    h1 = compute_h1_entropy(data)
    h2 = compute_h2_entropy(data)
    feat[32] = h1 / 8.0
    feat[33] = h2 / 8.0

    h0 = entropy
    feat[34] = min(h1 / h0, 1.0) if h0 > 1e-9 else 1.0
    feat[35] = min(h2 / h1, 1.0) if h1 > 1e-9 else 1.0

    lz_match_ratio, mean_match_length = _compute_lz_features(data)
    feat[36] = lz_match_ratio
    feat[37] = mean_match_length

    return feat


def _compute_delta_entropy_ratio(data: bytes) -> float:
    if len(data) < 2:
        return 1.0
    arr = np.frombuffer(data, dtype=np.uint8).astype(np.int16)
    deltas = np.diff(arr)
    deltas_u8 = np.mod(deltas, 256).astype(np.uint8)
    delta_hist = np.bincount(deltas_u8, minlength=256)
    delta_probs = delta_hist[delta_hist > 0] / len(deltas_u8)
    delta_entropy = float(-np.sum(delta_probs * np.log2(delta_probs)))
    orig_hist = np.bincount(np.frombuffer(data, dtype=np.uint8), minlength=256)
    orig_probs = orig_hist[orig_hist > 0] / len(data)
    orig_entropy = float(-np.sum(orig_probs * np.log2(orig_probs)))
    if orig_entropy < 1e-9:
        return 1.0
    return min(delta_entropy / orig_entropy, 2.0) / 2.0


def _compute_autocorrelation_lag1(data: bytes) -> float:
    if len(data) < 2:
        return 0.0
    arr = np.frombuffer(data, dtype=np.uint8).astype(np.float32)
    mean = np.mean(arr)
    var = np.var(arr)
    if var < 1e-9:
        return 1.0
    cov = np.mean((arr[:-1] - mean) * (arr[1:] - mean))
    return float(np.clip(cov / var, -1.0, 1.0) * 0.5 + 0.5)


def _compute_bigram_gini(data: bytes) -> float:
    if len(data) < 2:
        return 0.0
    arr = np.frombuffer(data, dtype=np.uint8)
    bigram_counts = np.zeros(65536, dtype=np.int64)
    indices = arr[:-1].astype(np.int64) * 256 + arr[1:].astype(np.int64)
    np.add.at(bigram_counts, indices, 1)
    nonzero = bigram_counts[bigram_counts > 0].astype(np.float64)
    if len(nonzero) <= 1:
        return 0.0
    total = nonzero.sum()
    nonzero.sort()
    n = len(nonzero)
    cumulative = np.cumsum(nonzero)
    gini = 1.0 - 2.0 * np.sum(cumulative) / (total * n) + 1.0 / n
    return float(np.clip(gini, 0.0, 1.0))


def _compute_chi_squared_uniform(data: bytes) -> float:
    if len(data) == 0:
        return 0.0
    hist = np.bincount(np.frombuffer(data, dtype=np.uint8), minlength=256).astype(np.float64)
    expected = len(data) / 256.0
    chi2 = float(np.sum((hist - expected) ** 2 / expected))
    return float(min(chi2 / (len(data) * 4.0), 1.0))


def _compute_nibble_entropy_ratio(data: bytes) -> float:
    if len(data) == 0:
        return 1.0
    arr = np.frombuffer(data, dtype=np.uint8)
    low = arr & 0x0F
    low_hist = np.bincount(low, minlength=16).astype(np.float64)
    low_probs = low_hist[low_hist > 0] / len(arr)
    low_entropy = float(-np.sum(low_probs * np.log2(low_probs)))
    full_hist = np.bincount(arr, minlength=256).astype(np.float64)
    full_probs = full_hist[full_hist > 0] / len(arr)
    full_entropy = float(-np.sum(full_probs * np.log2(full_probs)))
    if full_entropy < 1e-9:
        return 1.0
    return min(low_entropy / full_entropy, 1.0)


def _compute_zero_block_ratio(data: bytes, block_size: int = 8) -> float:
    if len(data) < block_size:
        return 0.0
    arr = np.frombuffer(data, dtype=np.uint8)
    n_full_blocks = len(arr) // block_size
    if n_full_blocks == 0:
        return 0.0
    blocks = arr[: n_full_blocks * block_size].reshape(n_full_blocks, block_size)
    zero_blocks = int(np.sum(np.all(blocks == 0, axis=1)))
    return zero_blocks / n_full_blocks


def _compute_word_boundary_density(data: bytes) -> float:
    if len(data) < 2:
        return 0.0
    transitions = 0
    for i in range(len(data) - 1):
        is_word_a = (65 <= data[i] <= 90) or (97 <= data[i] <= 122) or (48 <= data[i] <= 57)
        is_word_b = (65 <= data[i + 1] <= 90) or (97 <= data[i + 1] <= 122) or (48 <= data[i + 1] <= 57)
        if is_word_a != is_word_b:
            transitions += 1
    return min(transitions / (len(data) - 1), 1.0)


def _compute_sorted_freq_entropy(data: bytes) -> float:
    if len(data) == 0:
        return 0.0
    hist = np.bincount(np.frombuffer(data, dtype=np.uint8), minlength=256).astype(np.float64)
    sorted_freqs = np.sort(hist[hist > 0])[::-1]
    probs = sorted_freqs / sorted_freqs.sum()
    entropy = float(-np.sum(probs * np.log2(probs)))
    max_ent = np.log2(len(sorted_freqs)) if len(sorted_freqs) > 1 else 1.0
    return min(entropy / max_ent, 1.0) if max_ent > 0 else 0.0


def _compute_stride2_equality(data: bytes) -> float:
    if len(data) < 3:
        return 0.0
    arr = np.frombuffer(data, dtype=np.uint8)
    matches = int(np.sum(arr[:-2] == arr[2:]))
    return matches / (len(arr) - 2)


def extract_xgb_reorder_features(data: bytes) -> "NDArray[np.float32]":
    """Extract the 48-dimensional XGBoost reorder feature vector.

    Features 0-37 are identical to `extract_reorder_feature_vector`.
    Features 38-47 are additional transform-discriminative features:
      38: delta_entropy_ratio  - H(delta(data)) / H(data), normalized
      39: autocorrelation_lag1 - lag-1 autocorrelation, mapped to [0,1]
      40: bigram_gini          - Gini coefficient of bigram frequencies
      41: chi_squared_uniform  - chi-squared vs uniform, normalized
      42: nibble_entropy_ratio - H(low_nibble) / H(full_byte)
      43: zero_block_ratio     - fraction of 8-byte zero blocks
      44: word_boundary_density- alphanum/non-alphanum transitions
      45: byte_range_norm      - (max - min) / 255
      46: sorted_freq_entropy  - entropy of sorted frequency distribution
      47: stride2_equality     - fraction where data[i] == data[i+2]
    """
    if RUST_BINDINGS_AVAILABLE and hasattr(tai_p1_py, "compute_xgb_reorder_features_py"):
        return np.asarray(tai_p1_py.compute_xgb_reorder_features_py(data), dtype=np.float32)

    feat = np.zeros(XGB_REORDER_INPUT_DIM, dtype=np.float32)
    base = extract_reorder_feature_vector(data)
    feat[:REORDER_INPUT_DIM] = base

    if not data:
        return feat

    feat[38] = _compute_delta_entropy_ratio(data)
    feat[39] = _compute_autocorrelation_lag1(data)
    feat[40] = _compute_bigram_gini(data)
    feat[41] = _compute_chi_squared_uniform(data)
    feat[42] = _compute_nibble_entropy_ratio(data)
    feat[43] = _compute_zero_block_ratio(data)
    feat[44] = _compute_word_boundary_density(data)
    arr = np.frombuffer(data, dtype=np.uint8)
    feat[45] = (float(arr.max()) - float(arr.min())) / 255.0
    feat[46] = _compute_sorted_freq_entropy(data)
    feat[47] = _compute_stride2_equality(data)

    return feat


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
    """Convert coarse block-summary features to a legacy 32-dimensional vector.

    The richer reorder-MLP feature vector should be obtained with
    `extract_reorder_feature_vector(data)` because it matches the Rust runtime.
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
        features_list.append(extract_reorder_feature_vector(chunk))

    return np.stack(features_list) if features_list else np.zeros((0, 32), dtype=np.float32)


def looks_like_x86_elf(data: bytes) -> bool:
    if len(data) < 20 or data[:4] != b"\x7fELF":
        return False
    return data[18:20] in (b"\x03\x00", b"\x3e\x00")


def optimal_transforms_for_block(data: bytes) -> list[int]:
    """Determine optimal transforms for a block by empirical testing.

    This is a placeholder - in practice, you would test different
    transform combinations and measure compression ratio.
    """
    features = extract_features(data)
    actions = []

    block_type = features["block_type"]

    if looks_like_x86_elf(data):
        actions.append(14)  # BcjX86

    if block_type == BlockType.TEXT:
        actions.extend([0, 1])  # BWT, MTF
        if features["run_density"] > 0.3:
            actions.append(2)  # RLE

    elif block_type == BlockType.BINARY:
        if features["bwt_benefit_estimate"] > 0.3:
            actions.extend([0, 1])  # BWT, MTF
            if features["run_density"] > 0.4:
                actions.append(2)  # RLE

    elif block_type == BlockType.NUMERICAL:
        if features["run_density"] > 0.5 and features["zero_density"] < 0.3:
            actions.append(3)  # DeltaFirstOrder
        actions.extend([0, 1])  # BWT, MTF

    elif block_type == BlockType.REPETITIVE:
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
            for i, logit in enumerate(ppm_logits[: self.max_ppm_order]):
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
