"""Train XGBoost meta-selector for model confidence weighting.

This module trains an XGBoost model that predicts which compression
models are likely to perform well for the current context. It outputs
confidence weights that are fed to the Gated MLP Mixer.

The XGBoost model is trained offline on corpora like Silesia and Canterbury,
learning to predict per-model cross-entropy from the 41-dimensional feature
vector derived from recent context.

Usage:
    python train_xgboost.py --corpus-dir ./corpora --output-dir ./weights
"""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from tqdm import tqdm

from ml.sampler import corpus_file_is_candidate
from ml.xgboost_empirical import train_empirical_xgboost_selector

try:
    import wandb

    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

if TYPE_CHECKING:
    from numpy.typing import NDArray

try:
    import xgboost as xgb
    from xgboost import XGBRegressor
except ImportError:
    xgb = None
    XGBRegressor = None


_XGB_CORPUS_SKIP_SUFFIXES = frozenset({".bin", ".pt", ".pth", ".json", ".npz"})


def _gil_enabled() -> bool:
    fn = getattr(sys, "_is_gil_enabled", None)
    if fn is None:
        return True
    return bool(fn())


def _effective_parallel_mode(mode: str) -> str:
    m = mode.strip().lower()
    if m in ("thread", "threads", "t"):
        return "thread"
    if m in ("process", "processes", "p"):
        return "process"
    if m in ("auto", ""):
        return "thread" if not _gil_enabled() else "process"
    return "process"


def _default_parallel_workers(num_tasks: int) -> int:
    c = os.cpu_count() or 4
    return max(1, min(64, c, max(1, num_tasks)))


def generate_model_name(
    n_estimators: int,
    max_depth: int,
    learning_rate: float,
    sample_rate: float,
) -> str:
    parts = [
        "xgb",
        f"nest-{n_estimators}",
        f"d-{max_depth}",
        f"lr-{learning_rate:g}".replace(".", "p"),
        f"sr-{sample_rate}".replace(".", "p"),
    ]
    return "_".join(parts)


@dataclass
class ModelPrediction:
    """Container for model prediction results."""

    model_id: int
    log_prob: float
    correct: bool


@dataclass
class TrainingExample:
    """Single training example for XGBoost."""

    features: NDArray[np.float32]
    model_errors: NDArray[np.float32]
    true_byte: int


# NUM_MODELS = 13  # removed mamba3

# MODEL_NAMES = [
#     "ppm_1",
#     "ppm_2",
#     "ppm_4",
#     "ppm_8",
#     "markov_n",
#     "ctw",
#     "fenwick_0",
#     "fenwick_1",
#     "match_model",
#     "sam",
#     "rwkv",
#     "knn",
#     "mondrian",
# ]


def extract_position_features(
    data: bytes,
    position: int,
    window_size: int = 256,
) -> NDArray[np.float32]:
    """Extract 41-dimensional feature vector for a position.

    Feature groups:
    - Last N bytes (8): Raw byte values normalized
    - Order-0 frequencies (16): Coarsened histogram
    - PPM logits (8): Simulated PPM predictions
    - Entropy estimate (1): Local entropy
    - Position encoding (4): Sinusoidal position
    - Block metadata (3): Block type flags
    - SAM state depth (1): Simulated depth
    """
    features = np.zeros(41, dtype=np.float32)

    start = max(0, position - window_size)
    window = data[start:position]

    if len(window) >= 8:
        for j in range(8):
            features[j] = window[-(j + 1)] / 255.0

    if len(window) > 0:
        hist = np.zeros(256, dtype=np.int64)
        for b in window:
            hist[b] += 1

        bin_size = 16
        for b in range(16):
            features[8 + b] = np.sum(hist[b * bin_size : (b + 1) * bin_size]) / len(window)

        probs = hist[hist > 0] / len(window)
        if len(probs) > 0:
            entropy = -np.sum(probs * np.log2(probs))
            features[32] = entropy / 8.0

    for j in range(4):
        freq = 100.0 ** (j / 2)
        features[33 + j] = np.sin(position / freq)
        if j < 2:
            features[33 + j] = np.cos(position / freq)

    text_chars = sum(1 for b in window if 32 <= b < 127 or b in (10, 9, 13)) if window else 0
    text_ratio = text_chars / len(window) if window else 0

    features[37] = 1.0 if text_ratio > 0.7 else 0.0
    features[38] = 1.0 if text_ratio < 0.3 else 0.0
    features[39] = 1.0 if 0.3 <= text_ratio <= 0.7 else 0.0

    features[40] = min(position / 10000.0, 1.0)

    return features


def _read_file(p: Path) -> bytes | None:
    try:
        return p.read_bytes()
    except Exception:
        return None


def load_corpus_files(
    corpus_dir: Path,
    max_files: int = 100,
    max_size: int = 1024 * 1024,
    io_workers: int | None = None,
    parallel_mode: str = "auto",
) -> list[bytes]:
    """Load corpus files for training with parallel I/O."""
    files = []
    count = 0

    for file_path in corpus_dir.rglob("*"):
        if corpus_file_is_candidate(file_path, _XGB_CORPUS_SKIP_SUFFIXES):
            if count >= max_files:
                break
            files.append(file_path)
            count += 1

    if not files:
        return []

    if io_workers is None:
        io_workers = _default_parallel_workers(len(files))

    nw = max(1, min(io_workers, len(files)))
    parallel_backend = _effective_parallel_mode(parallel_mode)

    print(f"  Loading {len(files)} files with {nw} workers, backend={parallel_backend}")

    if nw <= 1:
        data_list = []
        for fp in tqdm(files, desc="Loading corpus", unit="file"):
            data = _read_file(fp)
            if data and len(data) <= max_size:
                data_list.append(data)
    else:
        chunksize = max(1, len(files) // (nw * 4))
        if parallel_backend == "thread":
            with ThreadPoolExecutor(max_workers=nw) as ex:
                results = list(
                    tqdm(
                        ex.map(_read_file, files, chunksize=chunksize),
                        total=len(files),
                        desc="Loading corpus",
                        unit="file",
                    )
                )
        else:
            with ProcessPoolExecutor(max_workers=nw) as ex:
                results = list(
                    tqdm(
                        ex.map(_read_file, files, chunksize=chunksize),
                        total=len(files),
                        desc="Loading corpus",
                        unit="file",
                    )
                )
        data_list = [d for d in results if d and len(d) <= max_size]

    print(f"  Loaded {len(data_list)} valid files")
    return data_list


def train_xgboost_meta_selector(
    corpus_dir: Path | None,
    output_dir: Path,
    n_estimators: int = 200,
    max_depth: int = 6,
    learning_rate: float = 0.1,
    sample_rate: float = 0.1,
    mode: str = "empirical-models",
    max_files: int | None = None,
    block_size: int = 32_768,
    max_docs: int | None = None,
    max_chunks: int | None = None,
    objective: str = "balanced",
    validation_ratio: float = 0.2,
    top_k: int = 3,
    transform_mode: str = "learned-reorder",
    chain_source: str = "selector",
    feature_mode: str = "raw+selector-transformed+delta",
    rank_objective: str = "rank:pairwise",
    eta_schedule: str = "warmup-cosine",
    warmup_round_fraction: float = 0.1,
    final_lr_factor: float = 0.1,
    early_stopping_rounds: int = 30,
    device: str = "auto",
    io_workers: int | None = None,
    parallel_mode: str = "auto",
    cache_dir: Path = Path("./cache"),
    wandb_project: str | None = None,
    wandb_run_name: str | None = None,
    chunk_labels_dir: Path | None = None,
) -> dict[str, Path]:
    """Train XGBoost meta-selector for model confidence prediction.

    Trains separate regressors for each model to predict its
    cross-entropy error, then combines them into confidence weights.
    """
    if mode != "empirical-models":
        raise ValueError(
            "Only mode='empirical-models' is currently supported by train_xgboost_meta_selector"
        )

    return train_empirical_xgboost_selector(
        corpus_dir=corpus_dir,
        output_dir=output_dir,
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        max_files=max_files,
        block_size=block_size,
        max_docs=max_docs,
        max_chunks=max_chunks,
        objective=objective,
        validation_ratio=validation_ratio,
        top_k=top_k,
        transform_mode=transform_mode,
        chain_source=chain_source,
        feature_mode=feature_mode,
        rank_objective=rank_objective,
        eta_schedule=eta_schedule,
        warmup_round_fraction=warmup_round_fraction,
        final_lr_factor=final_lr_factor,
        early_stopping_rounds=early_stopping_rounds,
        device=device,
        io_workers=io_workers,
        parallel_mode=parallel_mode,
        cache_dir=cache_dir,
        wandb_project=wandb_project,
        wandb_run_name=wandb_run_name,
        chunk_labels_dir=chunk_labels_dir,
    )


def _load_selector_metadata(model_dir: Path) -> dict[str, object]:
    metadata_files = sorted(model_dir.glob("*_metadata.json"))
    if not metadata_files:
        return {}

    try:
        return json.loads(metadata_files[-1].read_text())
    except Exception:
        return {}


class XGBoostMetaSelector:
    """XGBoost-based meta-selector for model confidence weighting.

    Loads trained XGBoost models and predicts confidence weights
    for each compression model based on feature context.
    """

    def __init__(self, model_dir: Path) -> None:
        if xgb is None:
            raise ImportError("xgboost is required")

        self.models: dict[str, xgb.Booster] = {}
        self.metadata = _load_selector_metadata(model_dir)
        self.model_names = list(
            self.metadata.get("candidate_names") or self.metadata.get("model_names") or []
        )

        for model_name in self.model_names:
            model_path = model_dir / f"xgb_{model_name}.json"
            if model_path.exists():
                booster = xgb.Booster()
                booster.load_model(str(model_path))
                self.models[model_name] = booster

    def predict_confidence_weights(
        self,
        features: NDArray[np.float32],
    ) -> NDArray[np.float32]:
        """Predict confidence weights for each model.

        Takes predicted costs and converts them to confidence weights
        (inverse relationship: lower predicted error = higher confidence).

        Args:
            features: Feature vector of shape (feature_dim,) or (n, feature_dim)

        Returns:
            Confidence weights of shape (num_models,) or (n, num_models)
        """
        if features.ndim == 1:
            features = features.reshape(1, -1)
            single = True
        else:
            single = False

        expected_feature_dim = self.metadata.get("feature_dim")
        if isinstance(expected_feature_dim, int) and features.shape[1] != expected_feature_dim:
            raise ValueError(
                f"Expected feature vectors with dimension {expected_feature_dim}, got {features.shape[1]}"
            )

        dmatrix = xgb.DMatrix(features)
        predicted_errors = np.zeros((len(features), len(self.model_names)), dtype=np.float32)

        for i, model_name in enumerate(self.model_names):
            if model_name in self.models:
                predicted_errors[:, i] = self.models[model_name].predict(dmatrix)

        confidence_weights = 1.0 / (predicted_errors + 1.0)

        row_sums = confidence_weights.sum(axis=1, keepdims=True)
        confidence_weights = confidence_weights / row_sums

        if single:
            return confidence_weights[0]
        return confidence_weights

    def get_top_models(
        self,
        features: NDArray[np.float32],
        k: int | None = None,
    ) -> list[tuple[str, float]]:
        """Get top-K most confident models for current context.

        Returns:
            List of (model_name, confidence_weight) tuples
        """
        if k is None:
            metadata_top_k = self.metadata.get("top_k")
            k = int(metadata_top_k) if isinstance(metadata_top_k, int) else 5

        weights = self.predict_confidence_weights(features)

        top_indices = np.argsort(weights)[-k:][::-1]

        return [(self.model_names[i], float(weights[i])) for i in top_indices]
