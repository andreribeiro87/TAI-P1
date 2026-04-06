"""Empirical XGBoost training for model shortlist selection.

This module trains XGBoost regressors on chunk-level features extracted from
real data and labels derived from actual Rust-side compression outcomes via
the `tai_p1_py` bindings.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from tqdm import tqdm

from ml.sampler import SKIP_TRAINING_ARTIFACT_SUFFIXES, corpus_file_is_candidate

try:
    import wandb

    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

try:
    import tai_p1_py

    RUST_BINDINGS_AVAILABLE = True
except ImportError:
    tai_p1_py = None
    RUST_BINDINGS_AVAILABLE = False

try:
    import xgboost as xgb
    from xgboost import XGBRegressor
except ImportError:
    xgb = None
    XGBRegressor = None

if TYPE_CHECKING:
    from numpy.typing import NDArray


EMPIRICAL_MODEL_SPECS: list[tuple[str, str]] = [
    ("order0", "Order0"),
    ("order0_adaptive", "Order0Adaptive"),
    ("order1", "Order1"),
    ("order2", "Order2"),
    ("order3", "Order3"),
    ("ppm_lite", "PpmLite"),
    ("ppm_z", "PpmZ"),
    ("fenwick_order0", "FenwickOrder0"),
    ("fenwick_order1", "FenwickOrder1"),
    ("fenwick_order2", "FenwickOrder2"),
    ("ppm_d", "PpmD"),
    ("ppm_star", "PpmStar"),
    ("lz77", "Lz77"),
    ("lz78", "Lz78"),
    ("cmix", "CMix"),
    ("fxcmix", "FxCmix"),
    ("lstm2", "Lstm2"),
    ("glibc_rand_byte", "GlibcRandByte"),
]


def _gil_enabled() -> bool:
    fn = getattr(sys, "_is_gil_enabled", None)
    if fn is None:
        return True
    return bool(fn())


def _effective_parallel_mode(mode: str) -> str:
    normalized = mode.strip().lower()
    if normalized in ("thread", "threads", "t"):
        return "thread"
    if normalized in ("process", "processes", "p"):
        return "process"
    if normalized in ("auto", ""):
        return "thread" if not _gil_enabled() else "process"
    return "process"


def _default_parallel_workers(num_tasks: int) -> int:
    cpu_count = os.cpu_count() or 4
    return max(1, min(64, cpu_count, max(1, num_tasks)))


def _read_file(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except Exception:
        return None


def _load_corpus_files(
    corpus_dir: Path,
    max_files: int,
    max_docs: int | None,
    io_workers: int | None,
    parallel_mode: str,
) -> list[bytes]:
    file_limit = max_docs if max_docs is not None else max_files
    file_paths: list[Path] = []
    for path in corpus_dir.rglob("*"):
        if corpus_file_is_candidate(path, SKIP_TRAINING_ARTIFACT_SUFFIXES):
            file_paths.append(path)
            if len(file_paths) >= file_limit:
                break

    if not file_paths:
        return []

    if io_workers is None:
        io_workers = _default_parallel_workers(len(file_paths))

    worker_count = max(1, min(io_workers, len(file_paths)))
    backend = _effective_parallel_mode(parallel_mode)
    chunksize = max(1, len(file_paths) // (worker_count * 4))

    if worker_count <= 1:
        results = [
            _read_file(path) for path in tqdm(file_paths, desc="Loading corpus", unit="file")
        ]
    elif backend == "thread":
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            results = list(
                tqdm(
                    executor.map(_read_file, file_paths, chunksize=chunksize),
                    total=len(file_paths),
                    desc="Loading corpus",
                    unit="file",
                )
            )
    else:
        with ProcessPoolExecutor(max_workers=worker_count) as executor:
            results = list(
                tqdm(
                    executor.map(_read_file, file_paths, chunksize=chunksize),
                    total=len(file_paths),
                    desc="Loading corpus",
                    unit="file",
                )
            )

    return [data for data in results if data]


def _chunk_documents(
    documents: list[bytes],
    block_size: int,
    max_chunks: int | None,
    min_chunk_size: int = 1024,
) -> list[bytes]:
    chunks: list[bytes] = []
    for document in documents:
        for start in range(0, len(document), block_size):
            chunk = document[start : start + block_size]
            if len(chunk) >= min_chunk_size:
                chunks.append(chunk)

    if max_chunks is not None and len(chunks) > max_chunks:
        rng = np.random.default_rng(42)
        selected = rng.choice(len(chunks), size=max_chunks, replace=False)
        chunks = [chunks[int(index)] for index in np.sort(selected)]

    return chunks


def _cache_path(
    corpus_dir: Path,
    cache_dir: Path,
    block_size: int,
    max_files: int,
    max_docs: int | None,
    max_chunks: int | None,
    objective: str,
    candidate_names: list[str],
) -> Path:
    payload = json.dumps(
        {
            "corpus_dir": str(corpus_dir.resolve()),
            "block_size": block_size,
            "max_files": max_files,
            "max_docs": max_docs,
            "max_chunks": max_chunks,
            "objective": objective,
            "candidate_names": candidate_names,
        },
        sort_keys=True,
    ).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()[:16]
    return cache_dir / f"xgb_empirical_{digest}.pkl"


def _normalize_minmax(values: NDArray[np.float32]) -> NDArray[np.float32]:
    if values.size == 0:
        return values
    vmin = float(np.min(values))
    vmax = float(np.max(values))
    if abs(vmax - vmin) < 1e-9:
        return np.zeros_like(values)
    return (values - vmin) / (vmax - vmin)


def _score_results(results: list[object], objective: str) -> NDArray[np.float32]:
    failure_penalty = 1e6
    bits_per_byte = np.array(
        [
            float(result.bits_per_byte)
            if result.lossless and result.error is None
            else failure_penalty
            for result in results
        ],
        dtype=np.float32,
    )
    time_density = np.array(
        [
            (float(result.compression_time_ms) + float(result.decompression_time_ms))
            / max(float(result.original_size), 1.0)
            if result.lossless and result.error is None
            else failure_penalty
            for result in results
        ],
        dtype=np.float32,
    )

    if objective == "ratio":
        return bits_per_byte
    if objective == "speed":
        return time_density
    if objective != "balanced":
        raise ValueError(f"Unsupported objective: {objective}")

    return (
        0.75 * _normalize_minmax(bits_per_byte)
        + 0.25 * _normalize_minmax(time_density)
        + (bits_per_byte >= failure_penalty).astype(np.float32) * failure_penalty
    ).astype(np.float32)


def _evaluate_chunk(
    args: tuple[bytes, list[str], str],
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    if not RUST_BINDINGS_AVAILABLE:
        raise RuntimeError("tai_p1_py is required for empirical XGBoost training")

    chunk, candidate_attr_names, objective = args
    local_tai_p1_py = __import__("tai_p1_py")
    kinds = [getattr(local_tai_p1_py.PyModelKind, name) for name in candidate_attr_names]
    features = np.asarray(local_tai_p1_py.compute_mlp_features(chunk), dtype=np.float32)
    results = local_tai_p1_py.evaluate_models(chunk, kinds, None, True)
    costs = _score_results(results, objective)
    return features, costs


def _prepare_empirical_training_data(
    corpus_dir: Path,
    block_size: int,
    max_files: int,
    max_docs: int | None,
    max_chunks: int | None,
    objective: str,
    candidate_names: list[str],
    candidate_attr_names: list[str],
    io_workers: int | None,
    parallel_mode: str,
    cache_dir: Path,
) -> tuple[NDArray[np.float32], NDArray[np.float32], dict[str, int]]:
    cache_path = _cache_path(
        corpus_dir,
        cache_dir,
        block_size,
        max_files,
        max_docs,
        max_chunks,
        objective,
        candidate_names,
    )
    if cache_path.exists():
        with cache_path.open("rb") as handle:
            cached = pickle.load(handle)
        return cached["features"], cached["costs"], cached["winner_histogram"]

    documents = _load_corpus_files(
        corpus_dir=corpus_dir,
        max_files=max_files,
        max_docs=max_docs,
        io_workers=io_workers,
        parallel_mode=parallel_mode,
    )
    chunks = _chunk_documents(documents, block_size=block_size, max_chunks=max_chunks)
    if not chunks:
        raise ValueError("No chunks available for empirical XGBoost training")

    if io_workers is None:
        io_workers = _default_parallel_workers(len(chunks))

    worker_count = max(1, min(io_workers, len(chunks)))
    backend = _effective_parallel_mode(parallel_mode)
    chunksize = max(1, len(chunks) // (worker_count * 4))
    tasks = [(chunk, candidate_attr_names, objective) for chunk in chunks]

    if worker_count <= 1:
        rows = [
            _evaluate_chunk(task) for task in tqdm(tasks, desc="Evaluating chunks", unit="chunk")
        ]
    elif backend == "thread":
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            rows = list(
                tqdm(
                    executor.map(_evaluate_chunk, tasks, chunksize=chunksize),
                    total=len(tasks),
                    desc="Evaluating chunks",
                    unit="chunk",
                )
            )
    else:
        with ProcessPoolExecutor(max_workers=worker_count) as executor:
            rows = list(
                tqdm(
                    executor.map(_evaluate_chunk, tasks, chunksize=chunksize),
                    total=len(tasks),
                    desc="Evaluating chunks",
                    unit="chunk",
                )
            )

    features = np.stack([row[0] for row in rows]).astype(np.float32)
    costs = np.stack([row[1] for row in rows]).astype(np.float32)
    winners = np.argmin(costs, axis=1)
    winner_histogram = {
        candidate_names[index]: int(np.sum(winners == index))
        for index in range(len(candidate_names))
    }

    cache_dir.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as handle:
        pickle.dump(
            {
                "features": features,
                "costs": costs,
                "winner_histogram": winner_histogram,
            },
            handle,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    return features, costs, winner_histogram


def _split_train_validation(
    features: NDArray[np.float32],
    costs: NDArray[np.float32],
    validation_ratio: float,
) -> tuple[
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
]:
    if len(features) < 5 or validation_ratio <= 0.0:
        return (
            features,
            costs,
            np.zeros((0, features.shape[1]), dtype=np.float32),
            np.zeros((0, costs.shape[1]), dtype=np.float32),
        )

    rng = np.random.default_rng(42)
    permutation = rng.permutation(len(features))
    val_count = max(1, int(len(features) * validation_ratio))
    val_indices = permutation[:val_count]
    train_indices = permutation[val_count:]

    return (
        features[train_indices],
        costs[train_indices],
        features[val_indices],
        costs[val_indices],
    )


def _build_model_base_name(
    n_estimators: int,
    max_depth: int,
    learning_rate: float,
    objective: str,
    block_size: int,
) -> str:
    return "_".join(
        [
            "xgb_empirical",
            f"nest-{n_estimators}",
            f"d-{max_depth}",
            f"lr-{learning_rate:g}".replace(".", "p"),
            f"obj-{objective}",
            f"blk-{block_size}",
        ]
    )


def train_empirical_xgboost_selector(
    corpus_dir: Path,
    output_dir: Path,
    n_estimators: int = 200,
    max_depth: int = 6,
    learning_rate: float = 0.1,
    max_files: int = 100,
    block_size: int = 65_536,
    max_docs: int | None = None,
    max_chunks: int | None = None,
    objective: str = "balanced",
    validation_ratio: float = 0.2,
    top_k: int = 3,
    io_workers: int | None = None,
    parallel_mode: str = "auto",
    cache_dir: Path = Path("./cache"),
    wandb_project: str | None = None,
    wandb_run_name: str | None = None,
) -> dict[str, Path]:
    if not RUST_BINDINGS_AVAILABLE:
        raise ImportError(
            "tai_p1_py is required for empirical XGBoost training. Install it with maturin develop."
        )
    if xgb is None or XGBRegressor is None:
        raise ImportError("xgboost is required. Install with: pip install xgboost")

    output_dir = output_dir / "xgb"
    output_dir.mkdir(parents=True, exist_ok=True)

    candidate_names = [name for name, _ in EMPIRICAL_MODEL_SPECS]
    candidate_attr_names = [attr for _, attr in EMPIRICAL_MODEL_SPECS]
    model_base_name = _build_model_base_name(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        objective=objective,
        block_size=block_size,
    )

    use_wandb = wandb_project is not None and WANDB_AVAILABLE
    if use_wandb:
        wandb.init(
            project=wandb_project,
            name=wandb_run_name,
            config={
                "mode": "empirical-models",
                "n_estimators": n_estimators,
                "max_depth": max_depth,
                "learning_rate": learning_rate,
                "max_files": max_files,
                "block_size": block_size,
                "max_docs": max_docs,
                "max_chunks": max_chunks,
                "objective": objective,
                "validation_ratio": validation_ratio,
                "top_k": top_k,
                "candidate_names": candidate_names,
            },
        )
    elif wandb_project is not None and not WANDB_AVAILABLE:
        print("Warning: wandb requested but not installed. Skipping W&B logging.")

    print(f"Preparing empirical XGBoost data from {corpus_dir}...")
    features, costs, winner_histogram = _prepare_empirical_training_data(
        corpus_dir=corpus_dir,
        block_size=block_size,
        max_files=max_files,
        max_docs=max_docs,
        max_chunks=max_chunks,
        objective=objective,
        candidate_names=candidate_names,
        candidate_attr_names=candidate_attr_names,
        io_workers=io_workers,
        parallel_mode=parallel_mode,
        cache_dir=cache_dir,
    )

    x_train, y_train, x_val, y_val = _split_train_validation(features, costs, validation_ratio)
    top_k = max(1, min(top_k, len(candidate_names)))

    model_paths: dict[str, Path] = {}
    predictions = np.zeros((len(x_val), len(candidate_names)), dtype=np.float32)

    for index, candidate_name in enumerate(candidate_names):
        print(f"  [{index + 1}/{len(candidate_names)}] Training selector for {candidate_name}...")
        model = XGBRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            objective="reg:squarederror",
            tree_method="hist",
            n_jobs=-1,
            random_state=42,
            verbosity=0,
        )
        model.fit(x_train, y_train[:, index])

        if len(x_val) > 0:
            predictions[:, index] = model.predict(x_val)

        model_path = output_dir / f"xgb_{candidate_name}.json"
        model.save_model(str(model_path))
        model_paths[candidate_name] = model_path

    validation_metrics: dict[str, float] = {}
    if len(x_val) > 0:
        actual_best = np.argmin(y_val, axis=1)
        predicted_best = np.argmin(predictions, axis=1)
        predicted_topk = np.argsort(predictions, axis=1)[:, :top_k]

        validation_metrics = {
            "val_mae": float(np.mean(np.abs(predictions - y_val))),
            "top1_accuracy": float(np.mean(actual_best == predicted_best)),
            f"top{top_k}_hit_rate": float(
                np.mean([actual_best[i] in predicted_topk[i] for i in range(len(actual_best))])
            ),
            "oracle_regret": float(
                np.mean(y_val[np.arange(len(y_val)), predicted_best] - np.min(y_val, axis=1))
            ),
        }
        print(
            "Validation: "
            f"top1={validation_metrics['top1_accuracy']:.3f} "
            f"top{top_k}={validation_metrics[f'top{top_k}_hit_rate']:.3f} "
            f"regret={validation_metrics['oracle_regret']:.4f}"
        )

    metadata = {
        "mode": "empirical-models",
        "feature_dim": int(features.shape[1]),
        "candidate_names": candidate_names,
        "candidate_attr_names": candidate_attr_names,
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "learning_rate": learning_rate,
        "max_files": max_files,
        "block_size": block_size,
        "max_docs": max_docs,
        "max_chunks": max_chunks,
        "objective": objective,
        "validation_ratio": validation_ratio,
        "top_k": top_k,
        "num_samples": int(len(features)),
        "winner_histogram": winner_histogram,
        "validation_metrics": validation_metrics,
        "model_base_name": model_base_name,
    }
    metadata_path = output_dir / f"{model_base_name}_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2))

    if use_wandb:
        wandb.log(
            {
                "num_samples": len(features),
                **validation_metrics,
            }
        )
        wandb.finish()

    print(f"Saved empirical XGBoost metadata to {metadata_path}")
    return model_paths
