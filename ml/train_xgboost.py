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

from ml.chunk_cache import ChunkCache
from ml.sampler import (
    SKIP_TRAINING_ARTIFACT_SUFFIXES,
    corpus_file_is_candidate,
)
from tqdm import tqdm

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


NUM_MODELS = 14

MODEL_NAMES = [
    "ppm_1",
    "ppm_2",
    "ppm_4",
    "ppm_8",
    "markov_n",
    "ctw",
    "fenwick_0",
    "fenwick_1",
    "match_model",
    "sam",
    "mamba3",
    "rwkv",
    "knn",
    "mondrian",
]


def simulate_model_predictions(
    data: bytes,
    block_size: int = 256,
) -> list[TrainingExample]:
    """Simulate model predictions for training data.

    This function simulates what each model's prediction error would be
    for each byte position. In practice, you would run actual model
    predictions here.

    For training, we use heuristics based on data characteristics to
    estimate model performance.
    """
    examples = []

    for i in range(block_size, len(data)):
        features = extract_position_features(data, i)
        true_byte = data[i]

        model_errors = estimate_model_errors(data, i, true_byte)

        examples.append(
            TrainingExample(
                features=features,
                model_errors=model_errors,
                true_byte=true_byte,
            )
        )

    return examples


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


def estimate_model_errors(
    data: bytes,
    position: int,
    true_byte: int,
) -> NDArray[np.float32]:
    """Estimate prediction error for each model.

    Returns negative log-probability for each model's prediction
    of the true byte.
    """
    errors = np.zeros(NUM_MODELS, dtype=np.float32)

    start = max(0, position - 256)
    window = data[start:position]

    if len(window) == 0:
        return np.full(NUM_MODELS, np.log(256), dtype=np.float32)

    hist = np.zeros(256, dtype=np.float32)
    for b in window:
        hist[b] += 1
    hist = hist / len(window)
    hist = np.clip(hist, 1e-10, 1.0)

    base_prob = hist[true_byte]
    base_error = -np.log(max(base_prob, 1e-10))

    entropy = -np.sum(hist[hist > 1e-10] * np.log2(hist[hist > 1e-10]))

    for j, name in enumerate(MODEL_NAMES):
        if "ppm" in name:
            order = int(name.split("_")[1])
            context_len = min(order, len(window))
            context = window[-context_len:] if context_len > 0 else b""

            prob = base_prob
            for b in context:
                if b == true_byte:
                    prob = min(prob * 1.5, 1.0)
                else:
                    prob = max(prob * 0.9, 1e-10)

            errors[j] = -np.log(max(prob, 1e-10))

        elif name == "markov_n":
            if len(window) >= 2:
                bigram_prob = hist[true_byte]
                for i in range(len(window) - 1):
                    if window[i] == window[-1]:
                        bigram_prob = min(bigram_prob * 1.2, 1.0)
                errors[j] = -np.log(max(bigram_prob, 1e-10))
            else:
                errors[j] = base_error

        elif name == "ctw":
            errors[j] = base_error * 0.9 + np.log(256) * 0.1

        elif "fenwick" in name:
            errors[j] = base_error

        elif name == "match_model":
            match_prob = 1.0 / 256
            for k in range(len(window) - 1, max(-1, len(window) - 100), -1):
                if window[k] == window[-1] if len(window) > 0 else False:
                    if k + 1 < len(window):
                        match_prob = 0.5 if window[k + 1] == true_byte else 0.1
                        break
            errors[j] = -np.log(max(match_prob, 1e-10))

        elif name == "sam":
            errors[j] = base_error * 0.85

        elif name == "mamba3":
            if entropy < 4.0:
                errors[j] = base_error * 0.7
            else:
                errors[j] = base_error * 1.1

        elif name == "rwkv":
            errors[j] = base_error * 0.9

        elif name == "knn":
            errors[j] = base_error * 0.95

        elif name == "mondrian":
            errors[j] = base_error * 1.05

    return errors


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


def prepare_training_data(
    corpus_files: list[bytes],
    sample_rate: float = 0.1,
    io_workers: int | None = None,
    parallel_mode: str = "auto",
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Prepare training data from corpus files with parallel processing.

    Returns:
        (features, model_errors) where:
        - features: shape (n_samples, 41)
        - model_errors: shape (n_samples, num_models)
    """
    print(f"Preparing training data (sample_rate={sample_rate})...")

    def process_file(data: bytes) -> tuple[list[NDArray[np.float32]], list[NDArray[np.float32]]]:
        features_list = []
        errors_list = []
        for example in simulate_model_predictions(data):
            if np.random.random() < sample_rate:
                features_list.append(example.features)
                errors_list.append(example.model_errors)
        return features_list, errors_list

    all_features: list[NDArray[np.float32]] = []
    all_errors: list[NDArray[np.float32]] = []

    if io_workers is None:
        io_workers = _default_parallel_workers(len(corpus_files))

    nw = max(1, min(io_workers, len(corpus_files)))
    parallel_backend = _effective_parallel_mode(parallel_mode)

    if nw <= 1:
        for data in tqdm(corpus_files, desc="Processing files", unit="file"):
            feats, errs = process_file(data)
            all_features.extend(feats)
            all_errors.extend(errs)
    else:
        chunksize = max(1, len(corpus_files) // (nw * 4))
        if parallel_backend == "thread":
            with ThreadPoolExecutor(max_workers=nw) as ex:
                results = list(
                    tqdm(
                        ex.map(process_file, corpus_files, chunksize=chunksize),
                        total=len(corpus_files),
                        desc="Processing files",
                        unit="file",
                    )
                )
        else:
            with ProcessPoolExecutor(max_workers=nw) as ex:
                results = list(
                    tqdm(
                        ex.map(process_file, corpus_files, chunksize=chunksize),
                        total=len(corpus_files),
                        desc="Processing files",
                        unit="file",
                    )
                )
        for feats, errs in results:
            all_features.extend(feats)
            all_errors.extend(errs)

    if not all_features:
        return np.zeros((0, 41), dtype=np.float32), np.zeros((0, NUM_MODELS), dtype=np.float32)

    print(f"  Prepared {len(all_features)} training samples")
    return np.stack(all_features), np.stack(all_errors)


def train_xgboost_meta_selector(
    corpus_dir: Path,
    output_dir: Path,
    n_estimators: int = 200,
    max_depth: int = 6,
    learning_rate: float = 0.1,
    sample_rate: float = 0.1,
    max_files: int = 100,
    io_workers: int | None = None,
    parallel_mode: str = "auto",
    cache_dir: Path = Path("./cache"),
    wandb_project: str | None = None,
    wandb_run_name: str | None = None,
) -> dict[str, Path]:
    """Train XGBoost meta-selector for model confidence prediction.

    Trains separate regressors for each model to predict its
    cross-entropy error, then combines them into confidence weights.
    """
    if xgb is None:
        raise ImportError("xgboost is required. Install with: pip install xgboost")

    output_dir = output_dir / "xgb"
    output_dir.mkdir(parents=True, exist_ok=True)

    model_base_name = generate_model_name(n_estimators, max_depth, learning_rate, sample_rate)
    print(f"Model name base: {model_base_name}")

    gil_note = "disabled" if not _gil_enabled() else "enabled"
    print(f"Python GIL: {gil_note} (parallel default: {_effective_parallel_mode(parallel_mode)})")

    use_wandb = wandb_project is not None and WANDB_AVAILABLE
    if use_wandb:
        wandb.init(
            project=wandb_project,
            name=wandb_run_name,
            config={
                "n_estimators": n_estimators,
                "max_depth": max_depth,
                "learning_rate": learning_rate,
                "sample_rate": sample_rate,
                "max_files": max_files,
                "model_base_name": model_base_name,
            },
        )
    elif wandb_project is not None and not WANDB_AVAILABLE:
        print("Warning: wandb requested but not installed. Skipping W&B logging.")

    cache = ChunkCache(cache_dir=cache_dir)
    cache_key = f"xgb_{max_files}_{max_size(1024 * 1024)}"
    cache_exists = (cache_dir / f"xgb_cache_{hash(str(corpus_dir)) % 100000}.pkl").exists()

    if cache_exists:
        print(f"Loading cached training data...")
        try:
            import pickle

            cache_path = cache_dir / f"xgb_cache_{hash(str(corpus_dir)) % 100000}.pkl"
            with open(cache_path, "rb") as f:
                cached = pickle.load(f)
            features, model_errors = cached["features"], cached["errors"]
            print(f"  Loaded {len(features)} cached samples")
        except Exception:
            features = None
            model_errors = None
    else:
        features = None
        model_errors = None

    if features is None:
        print(f"\n{'=' * 70}")
        print("LOADING AND PROCESSING CORPUS")
        print(f"{'=' * 70}")

        corpus_files = load_corpus_files(
            corpus_dir,
            max_files=max_files,
            io_workers=io_workers,
            parallel_mode=parallel_mode,
        )
        print(f"Loaded {len(corpus_files)} files")

        print("\nPreparing training data...")
        features, model_errors = prepare_training_data(
            corpus_files,
            sample_rate=sample_rate,
            io_workers=io_workers,
            parallel_mode=parallel_mode,
        )

        print(f"\nSaving to cache...")
        try:
            import pickle

            cache_path = cache_dir / f"xgb_cache_{hash(str(corpus_dir)) % 100000}.pkl"
            cache_dir.mkdir(parents=True, exist_ok=True)
            with open(cache_path, "wb") as f:
                pickle.dump({"features": features, "errors": model_errors}, f)
            print(f"  Cache saved to: {cache_path}")
        except Exception as e:
            print(f"  Warning: Could not save cache: {e}")

    if len(features) == 0:
        raise ValueError("No training data extracted from corpus")

    print(f"\n{'=' * 70}")
    print("TRAINING XGBOOST MODELS")
    print(f"{'=' * 70}")
    print(f"Training data: {len(features)} samples, {features.shape[1]} features")

    model_paths = {}

    for i, model_name in enumerate(MODEL_NAMES):
        print(f"  [{i + 1}/{NUM_MODELS}] Training for {model_name}...")

        y = model_errors[:, i]

        model = XGBRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            objective="reg:squarederror",
            n_jobs=-1,
            random_state=42,
        )

        model.fit(features, y)

        model_path = output_dir / f"xgb_{model_name}.json"
        model.save_model(str(model_path))
        model_paths[model_name] = model_path

        if use_wandb:
            wandb.log({f"model_trained": model_name, "step": i})

    metadata = {
        "num_models": NUM_MODELS,
        "model_names": MODEL_NAMES,
        "feature_dim": 41,
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "learning_rate": learning_rate,
        "sample_rate": sample_rate,
        "max_files": max_files,
        "num_samples": len(features),
        "model_base_name": model_base_name,
    }
    metadata_path = output_dir / f"{model_base_name}_metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nSaved metadata to {metadata_path}")
    print(f"Models saved to {output_dir}")

    if use_wandb:
        wandb.finish()

    return model_paths


class XGBoostMetaSelector:
    """XGBoost-based meta-selector for model confidence weighting.

    Loads trained XGBoost models and predicts confidence weights
    for each compression model based on feature context.
    """

    def __init__(self, model_dir: Path) -> None:
        if xgb is None:
            raise ImportError("xgboost is required")

        self.models: dict[str, xgb.Booster] = {}

        for model_name in MODEL_NAMES:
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

        Takes predicted errors and converts them to confidence weights
        (inverse relationship: lower predicted error = higher confidence).

        Args:
            features: Feature vector of shape (41,) or (n, 41)

        Returns:
            Confidence weights of shape (num_models,) or (n, num_models)
        """
        if features.ndim == 1:
            features = features.reshape(1, -1)
            single = True
        else:
            single = False

        dmatrix = xgb.DMatrix(features)
        predicted_errors = np.zeros((len(features), NUM_MODELS), dtype=np.float32)

        for i, model_name in enumerate(MODEL_NAMES):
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
        k: int = 5,
    ) -> list[tuple[str, float]]:
        """Get top-K most confident models for current context.

        Returns:
            List of (model_name, confidence_weight) tuples
        """
        weights = self.predict_confidence_weights(features)

        top_indices = np.argsort(weights)[-k:][::-1]

        return [(MODEL_NAMES[i], float(weights[i])) for i in top_indices]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train XGBoost meta-selector")
    parser.add_argument(
        "--corpus-dir",
        type=Path,
        required=True,
        help="Path to corpus directory",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./weights"),
        help="Output directory for trained models",
    )
    parser.add_argument(
        "--n-estimators",
        type=int,
        default=200,
        help="Number of boosting rounds",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=6,
        help="Maximum tree depth",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.1,
        help="Learning rate",
    )
    parser.add_argument(
        "--sample-rate",
        type=float,
        default=0.1,
        help="Sampling rate for training examples",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=100,
        help="Maximum number of corpus files to use",
    )
    parser.add_argument(
        "--io-workers",
        type=int,
        default=None,
        help="Parallel workers for I/O (default: min(64, CPUs))",
    )
    parser.add_argument(
        "--parallel-mode",
        default="auto",
        help="auto, thread, or process",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("./cache"),
        help="Directory for caching",
    )
    parser.add_argument(
        "--wandb-project",
        type=str,
        default=None,
        help="Weights & Biases project name",
    )
    parser.add_argument(
        "--wandb-run-name",
        type=str,
        default=None,
        help="Weights & Biases run name",
    )

    args = parser.parse_args()

    train_xgboost_meta_selector(
        corpus_dir=args.corpus_dir,
        output_dir=args.output_dir,
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        learning_rate=args.learning_rate,
        sample_rate=args.sample_rate,
        max_files=args.max_files,
        io_workers=args.io_workers,
        parallel_mode=args.parallel_mode,
        cache_dir=args.cache_dir,
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run_name,
    )
