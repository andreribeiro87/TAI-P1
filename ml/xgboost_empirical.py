"""Empirical XGBoost training for model shortlist selection.

This module trains XGBoost regressors on chunk-level features extracted from
real data and labels derived from actual Rust-side compression outcomes via
the `tai_p1_py` bindings. By default, each chunk is first routed through the
learned reorder policy backed by `weights/bin`, and the selector is trained on
the transformed bytes that the compression models will actually see.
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

from ml.chunk_label_training_data import load_xgboost_chunk_label_dataset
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
    ("glibc_rand_byte", "GlibcRandByte"),
]

_EMPIRICAL_TRANSFORM_MODES = frozenset({"learned-reorder", "raw"})


def _normalize_transform_mode(mode: str) -> str:
    normalized = mode.strip().lower().replace("_", "-")
    if normalized in ("learned-reorder", "reorder", "auto", "selected-chain"):
        return "learned-reorder"
    if normalized in ("raw", "identity", "none", "no-transform"):
        return "raw"
    raise ValueError(
        f"Unsupported transform mode: {mode}. Expected one of: {sorted(_EMPIRICAL_TRANSFORM_MODES)}"
    )


def _normalize_xgb_device(device: str) -> str:
    normalized = device.strip().lower()
    if normalized in ("", "auto"):
        return "auto"
    if normalized in ("cpu",):
        return "cpu"
    if normalized in ("cuda", "gpu"):
        return "cuda"
    raise ValueError("XGBoost device must be one of: auto, cpu, cuda")


def _resolve_xgb_training_backend(device: str) -> dict[str, object]:
    normalized = _normalize_xgb_device(device)
    if normalized == "cpu":
        return {"tree_method": "hist"}

    probe_x = np.asarray(
        [[0.0, 0.0], [0.2, 0.1], [0.4, 0.2], [0.6, 0.3], [0.8, 0.4], [1.0, 0.5]],
        dtype=np.float32,
    )
    probe_y = np.asarray([0.0, 0.1, 0.2, 0.3, 0.4, 0.5], dtype=np.float32)
    candidate_params: list[dict[str, object]] = [
        {"tree_method": "hist", "device": "cuda"},
        {"tree_method": "gpu_hist"},
        {"tree_method": "hist"},
    ]
    if normalized == "auto":
        probe_candidates = candidate_params
    else:
        probe_candidates = candidate_params[:-1] + [{"tree_method": "hist"}]

    last_error: Exception | None = None
    for params in probe_candidates:
        try:
            model = XGBRegressor(
                n_estimators=4,
                max_depth=2,
                learning_rate=0.3,
                objective="reg:squarederror",
                n_jobs=1,
                random_state=0,
                verbosity=0,
                **params,
            )
            model.fit(probe_x, probe_y)
            if normalized == "auto" and params == {"tree_method": "hist"}:
                print("  XGBoost GPU backend unavailable; falling back to CPU hist.")
            elif normalized == "cuda" and params == {"tree_method": "hist"}:
                print(
                    "  Requested CUDA training, but GPU XGBoost is unavailable; falling back to CPU hist."
                )
            return params
        except Exception as exc:  # pragma: no cover - depends on local XGBoost build/runtime
            last_error = exc

    raise RuntimeError(f"Unable to initialize an XGBoost training backend: {last_error}")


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
    max_files: int | None,
    max_docs: int | None,
    io_workers: int | None,
    parallel_mode: str,
) -> list[bytes]:
    file_limit = max_docs if max_docs is not None else max_files
    file_paths: list[Path] = []
    for path in corpus_dir.rglob("*"):
        if corpus_file_is_candidate(path, SKIP_TRAINING_ARTIFACT_SUFFIXES):
            file_paths.append(path)
            if file_limit is not None and len(file_paths) >= file_limit:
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
    max_files: int | None,
    max_docs: int | None,
    max_chunks: int | None,
    objective: str,
    candidate_names: list[str],
    transform_mode: str,
    reorder_weights_signature: str,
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
            "transform_mode": transform_mode,
            "reorder_weights_signature": reorder_weights_signature,
        },
        sort_keys=True,
    ).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()[:16]
    return cache_dir / f"xgb_empirical_{digest}.pkl"


def _reorder_weights_dir() -> Path:
    return Path(os.environ.get("REORDER_WEIGHTS_DIR", "ml/weights/reorder/bin"))


def _reorder_weights_signature(transform_mode: str) -> str:
    if transform_mode == "raw":
        return "raw"

    weights_dir = _reorder_weights_dir()
    if not weights_dir.exists():
        return f"missing:{weights_dir}"

    relevant = sorted(weights_dir.glob("*reorder*.bin"))
    if not relevant:
        return f"empty:{weights_dir}"

    payload = json.dumps(
        [
            {
                "name": path.name,
                "size": path.stat().st_size,
                "mtime_ns": path.stat().st_mtime_ns,
            }
            for path in relevant
        ],
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _transform_chain_name(transform_kinds: list[object]) -> str:
    if not transform_kinds:
        return "identity"
    return "->".join(getattr(kind, "name", str(kind)) for kind in transform_kinds)


def _select_chunk_payload(
    local_tai_p1_py: object,
    chunk: bytes,
    transform_mode: str,
) -> tuple[bytes, list[object] | None, str]:
    if transform_mode == "raw":
        return chunk, None, "identity"

    if not hasattr(local_tai_p1_py, "select_transform_chain"):
        raise RuntimeError(
            "tai_p1_py.select_transform_chain is required for learned-reorder XGBoost training. "
            "Rebuild the bindings with maturin develop."
        )

    selected = local_tai_p1_py.select_transform_chain(chunk)
    transformed_chunk = bytes(selected.data)
    transform_kinds = list(selected.transform_kinds)
    return transformed_chunk, transform_kinds or None, _transform_chain_name(transform_kinds)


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
    args: tuple[bytes, list[str], str, str],
) -> tuple[NDArray[np.float32], NDArray[np.float32], str]:
    if not RUST_BINDINGS_AVAILABLE:
        raise RuntimeError("tai_p1_py is required for empirical XGBoost training")

    chunk, candidate_attr_names, objective, transform_mode = args
    local_tai_p1_py = __import__("tai_p1_py")
    kinds = [getattr(local_tai_p1_py.PyModelKind, name) for name in candidate_attr_names]
    transformed_chunk, transform_kinds, transform_name = _select_chunk_payload(
        local_tai_p1_py,
        chunk,
        transform_mode,
    )
    features = np.asarray(local_tai_p1_py.compute_mlp_features(transformed_chunk), dtype=np.float32)
    results = local_tai_p1_py.evaluate_models(chunk, kinds, transform_kinds, True)
    costs = _score_results(results, objective)
    return features, costs, transform_name


def _prepare_empirical_training_data(
    corpus_dir: Path,
    block_size: int,
    max_files: int | None,
    max_docs: int | None,
    max_chunks: int | None,
    objective: str,
    candidate_names: list[str],
    candidate_attr_names: list[str],
    io_workers: int | None,
    parallel_mode: str,
    cache_dir: Path,
    transform_mode: str,
) -> tuple[NDArray[np.float32], NDArray[np.float32], dict[str, int], dict[str, int]]:
    reorder_signature = _reorder_weights_signature(transform_mode)
    cache_path = _cache_path(
        corpus_dir,
        cache_dir,
        block_size,
        max_files,
        max_docs,
        max_chunks,
        objective,
        candidate_names,
        transform_mode,
        reorder_signature,
    )
    if cache_path.exists():
        with cache_path.open("rb") as handle:
            cached = pickle.load(handle)
        return (
            cached["features"],
            cached["costs"],
            cached["winner_histogram"],
            cached.get("transform_histogram", {}),
        )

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

    print(
        "  Loaded "
        f"{len(documents):,} documents into {len(chunks):,} chunk(s) "
        f"with block size {block_size:,} bytes"
    )

    if io_workers is None:
        io_workers = _default_parallel_workers(len(chunks))

    worker_count = max(1, min(io_workers, len(chunks)))
    backend = _effective_parallel_mode(parallel_mode)
    chunksize = max(1, len(chunks) // (worker_count * 4))
    tasks = [(chunk, candidate_attr_names, objective, transform_mode) for chunk in chunks]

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
    transform_histogram: dict[str, int] = {}
    for _, _, transform_name in rows:
        transform_histogram[transform_name] = transform_histogram.get(transform_name, 0) + 1

    cache_dir.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as handle:
        pickle.dump(
            {
                "features": features,
                "costs": costs,
                "winner_histogram": winner_histogram,
                "transform_histogram": transform_histogram,
            },
            handle,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    return features, costs, winner_histogram, transform_histogram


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


def _compute_ndcg(
    actual_costs: "NDArray[np.float32]",
    predicted_costs: "NDArray[np.float32]",
    k: int,
) -> float:
    n = actual_costs.shape[0]
    if n == 0:
        return 0.0

    relevance = -actual_costs
    relevance = relevance - relevance.min(axis=1, keepdims=True)
    rel_max = relevance.max(axis=1, keepdims=True)
    rel_max = np.where(rel_max < 1e-9, 1.0, rel_max)
    relevance = relevance / rel_max

    predicted_order = np.argsort(predicted_costs, axis=1)[:, :k]
    ideal_order = np.argsort(-relevance, axis=1)[:, :k]

    discounts = 1.0 / np.log2(np.arange(2, k + 2, dtype=np.float64))

    dcg = 0.0
    idcg = 0.0
    for i in range(n):
        dcg += float(np.sum(relevance[i, predicted_order[i]] * discounts[: len(predicted_order[i])]))
        idcg += float(np.sum(relevance[i, ideal_order[i]] * discounts[: len(ideal_order[i])]))

    return dcg / idcg if idcg > 0 else 0.0


def train_empirical_xgboost_selector(
    corpus_dir: Path | None,
    output_dir: Path,
    n_estimators: int = 200,
    max_depth: int = 6,
    learning_rate: float = 0.1,
    max_files: int | None = None,
    block_size: int = 32_768,
    max_docs: int | None = None,
    max_chunks: int | None = None,
    objective: str = "balanced",
    validation_ratio: float = 0.2,
    top_k: int = 3,
    transform_mode: str = "learned-reorder",
    device: str = "auto",
    io_workers: int | None = None,
    parallel_mode: str = "auto",
    cache_dir: Path = Path("./cache"),
    wandb_project: str | None = None,
    wandb_run_name: str | None = None,
    chunk_labels_dir: Path | None = None,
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
    transform_mode = _normalize_transform_mode(transform_mode)
    xgb_backend = _resolve_xgb_training_backend(device)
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
                "transform_mode": transform_mode,
                "xgb_device_request": _normalize_xgb_device(device),
                "xgb_training_backend": xgb_backend,
                "candidate_names": candidate_names,
                "chunk_labels_dir": str(chunk_labels_dir) if chunk_labels_dir is not None else None,
            },
        )
    elif wandb_project is not None and not WANDB_AVAILABLE:
        print("Warning: wandb requested but not installed. Skipping W&B logging.")

    dataset_metadata: dict[str, object] = {}
    if chunk_labels_dir is not None:
        chunk_labels_dir = chunk_labels_dir.resolve()
        print(f"Preparing empirical XGBoost data from saved chunk labels in {chunk_labels_dir}...")
        print(f"  Transform mode: {transform_mode}")
        print(f"  XGBoost backend: {xgb_backend}")
        features, costs, winner_histogram, transform_histogram, dataset_metadata = (
            load_xgboost_chunk_label_dataset(
                chunk_labels_dir,
                transform_mode=transform_mode,
                max_chunks=max_chunks,
            )
        )
        dataset_objective = dataset_metadata.get("metadata", {}).get("objective")
        if dataset_objective is not None and str(dataset_objective) != objective:
            raise ValueError(
                f"Chunk-label dataset objective is {dataset_objective!r}, but train-xgb was called with objective={objective!r}"
            )
    else:
        if corpus_dir is None:
            raise ValueError("Provide either corpus_dir or chunk_labels_dir")
        print(f"Preparing empirical XGBoost data from {corpus_dir}...")
        print(f"  Transform mode: {transform_mode}")
        print(f"  XGBoost backend: {xgb_backend}")
        features, costs, winner_histogram, transform_histogram = _prepare_empirical_training_data(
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
            transform_mode=transform_mode,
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
            reg_alpha=0.1,
            reg_lambda=1.0,
            subsample=0.8,
            colsample_bytree=0.8,
            n_jobs=-1,
            random_state=42,
            verbosity=0,
            **xgb_backend,
        )
        fit_kwargs: dict[str, object] = {}
        if len(x_val) > 0:
            fit_kwargs["eval_set"] = [(x_val, y_val[:, index])]
            fit_kwargs["verbose"] = False
        model.fit(x_train, y_train[:, index], **fit_kwargs)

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
        oracle_costs = np.min(y_val, axis=1)

        tolerant_top1_correct = 0
        tolerant_topk_correct = 0
        tolerance = 0.01
        for i in range(len(y_val)):
            pred_cost = y_val[i, predicted_best[i]]
            oracle_cost = oracle_costs[i]
            threshold = oracle_cost * (1.0 + tolerance) if oracle_cost > 0 else tolerance
            if pred_cost <= threshold:
                tolerant_top1_correct += 1
            topk_costs = y_val[i, predicted_topk[i]]
            if np.min(topk_costs) <= threshold:
                tolerant_topk_correct += 1

        n_val = len(y_val)
        n_models = y_val.shape[1]

        ndcg_at_3 = _compute_ndcg(y_val, predictions, k=3)
        ndcg_at_5 = _compute_ndcg(y_val, predictions, k=min(5, n_models))

        concordant = 0
        discordant = 0
        for i in range(n_val):
            for a in range(n_models):
                for b in range(a + 1, n_models):
                    actual_diff = y_val[i, a] - y_val[i, b]
                    pred_diff = predictions[i, a] - predictions[i, b]
                    if actual_diff * pred_diff > 0:
                        concordant += 1
                    elif actual_diff * pred_diff < 0:
                        discordant += 1
        total_pairs = concordant + discordant
        kendall_tau = (concordant - discordant) / total_pairs if total_pairs > 0 else 0.0

        pairwise_correct = concordant / (concordant + discordant) if (concordant + discordant) > 0 else 0.0

        validation_metrics = {
            "val_mae": float(np.mean(np.abs(predictions - y_val))),
            "top1_accuracy": float(np.mean(actual_best == predicted_best)),
            f"top{top_k}_hit_rate": float(
                np.mean([actual_best[i] in predicted_topk[i] for i in range(len(actual_best))])
            ),
            "oracle_regret": float(
                np.mean(y_val[np.arange(n_val), predicted_best] - oracle_costs)
            ),
            "tolerant_top1": float(tolerant_top1_correct / n_val),
            f"tolerant_top{top_k}": float(tolerant_topk_correct / n_val),
            "ndcg_at_3": float(ndcg_at_3),
            "ndcg_at_5": float(ndcg_at_5),
            "pairwise_accuracy": float(pairwise_correct),
            "kendall_tau": float(kendall_tau),
        }
        print(
            "Validation: "
            f"top1={validation_metrics['top1_accuracy']:.3f} "
            f"top{top_k}={validation_metrics[f'top{top_k}_hit_rate']:.3f} "
            f"regret={validation_metrics['oracle_regret']:.4f} "
            f"tolerant_top1={validation_metrics['tolerant_top1']:.3f} "
            f"ndcg@3={ndcg_at_3:.3f} "
            f"kendall_tau={kendall_tau:.3f}"
        )

        per_model_regret: dict[str, float] = {}
        per_model_selection_count: dict[str, int] = {}
        confusion_pairs: dict[str, int] = {}
        for i in range(n_val):
            true_name = candidate_names[actual_best[i]]
            pred_name = candidate_names[predicted_best[i]]
            per_model_selection_count[pred_name] = per_model_selection_count.get(pred_name, 0) + 1
            regret_i = y_val[i, predicted_best[i]] - oracle_costs[i]
            if true_name != pred_name:
                pair_key = f"{true_name}<-{pred_name}"
                confusion_pairs[pair_key] = confusion_pairs.get(pair_key, 0) + 1
            per_model_regret.setdefault(true_name, []).append(regret_i)  # type: ignore[arg-type]

        per_model_mean_regret = {
            name: float(np.mean(regrets)) for name, regrets in per_model_regret.items()
        }
        validation_metrics["per_model_regret"] = per_model_mean_regret  # type: ignore[assignment]

        top_confusions = sorted(confusion_pairs.items(), key=lambda x: -x[1])[:10]
        if top_confusions:
            print("Top confusion pairs (true<-predicted):")
            for pair, count in top_confusions:
                print(f"  {pair}: {count} ({100*count/n_val:.1f}%)")

        worst_regret = sorted(per_model_mean_regret.items(), key=lambda x: -x[1])[:5]
        if worst_regret:
            print("Highest per-model mean regret:")
            for name, regret in worst_regret:
                print(f"  {name}: {regret:.4f}")

    metadata = {
        "mode": "empirical-models",
        "feature_dim": int(features.shape[1]),
        "candidate_names": candidate_names,
        "candidate_attr_names": candidate_attr_names,
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "learning_rate": learning_rate,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "max_files": max_files,
        "block_size": block_size,
        "max_docs": max_docs,
        "max_chunks": max_chunks,
        "objective": objective,
        "validation_ratio": validation_ratio,
        "top_k": top_k,
        "transform_mode": transform_mode,
        "transform_weights_signature": _reorder_weights_signature(transform_mode),
        "transform_histogram": transform_histogram,
        "xgb_device_request": _normalize_xgb_device(device),
        "xgb_training_backend": xgb_backend,
        "training_data_source": "chunk-labels" if chunk_labels_dir is not None else "corpus",
        "chunk_labels_dir": str(chunk_labels_dir) if chunk_labels_dir is not None else None,
        "chunk_label_dataset_objective": dataset_metadata.get("metadata", {}).get("objective")
        if dataset_metadata
        else None,
        "chunk_label_dataset_block_size": dataset_metadata.get("metadata", {}).get("block_size")
        if dataset_metadata
        else None,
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
                "num_transform_chains": len(transform_histogram),
                **validation_metrics,
            }
        )
        wandb.finish()

    print(f"Saved empirical XGBoost metadata to {metadata_path}")
    return model_paths
