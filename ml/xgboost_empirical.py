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
_EMPIRICAL_CHAIN_SOURCES = frozenset({"raw", "selector", "oracle"})
_EMPIRICAL_FEATURE_MODES = frozenset(
    {
        "raw",
        "selector-transformed",
        "oracle-transformed",
        "raw+selector-transformed",
        "raw+oracle-transformed",
        "raw+selector-transformed+delta",
        "raw+oracle-transformed+delta",
    }
)


def _normalize_transform_mode(mode: str) -> str:
    normalized = mode.strip().lower().replace("_", "-")
    if normalized in ("learned-reorder", "reorder", "auto", "selected-chain"):
        return "learned-reorder"
    if normalized in ("raw", "identity", "none", "no-transform"):
        return "raw"
    raise ValueError(
        f"Unsupported transform mode: {mode}. Expected one of: {sorted(_EMPIRICAL_TRANSFORM_MODES)}"
    )


def _normalize_chain_source(chain_source: str) -> str:
    normalized = chain_source.strip().lower()
    if normalized not in _EMPIRICAL_CHAIN_SOURCES:
        raise ValueError(
            f"Unsupported chain source: {chain_source}. Expected one of: {sorted(_EMPIRICAL_CHAIN_SOURCES)}"
        )
    return normalized


def _normalize_feature_mode(feature_mode: str) -> str:
    normalized = feature_mode.strip().lower()
    if normalized not in _EMPIRICAL_FEATURE_MODES:
        raise ValueError(
            f"Unsupported feature mode: {feature_mode}. Expected one of: {sorted(_EMPIRICAL_FEATURE_MODES)}"
        )
    return normalized


def _combine_context_features(
    raw_features: NDArray[np.float32],
    transformed_features: NDArray[np.float32] | None,
    feature_mode: str,
) -> NDArray[np.float32]:
    if feature_mode == "raw":
        return raw_features.astype(np.float32)
    if transformed_features is None:
        raise ValueError(f"feature_mode={feature_mode!r} requires transformed features")

    if feature_mode in {"selector-transformed", "oracle-transformed"}:
        return transformed_features.astype(np.float32)
    if feature_mode in {"raw+selector-transformed", "raw+oracle-transformed"}:
        return np.concatenate([raw_features, transformed_features], axis=-1).astype(np.float32)
    if feature_mode in {
        "raw+selector-transformed+delta",
        "raw+oracle-transformed+delta",
    }:
        return np.concatenate(
            [raw_features, transformed_features, transformed_features - raw_features],
            axis=-1,
        ).astype(np.float32)

    raise ValueError(f"Unsupported feature mode: {feature_mode!r}")


def _model_family_name(model_name: str) -> str:
    if model_name.startswith("order"):
        return "order"
    if model_name.startswith("fenwick"):
        return "fenwick"
    if model_name.startswith("ppm"):
        return "ppm"
    if model_name.startswith("lz"):
        return "lz"
    if model_name in {"cmix", "fxcmix"}:
        return "cmix"
    if model_name == "glibc_rand_byte":
        return "random"
    return "other"


def _model_order_value(model_name: str) -> float:
    if model_name.startswith("order"):
        tail = model_name.removeprefix("order")
        return float(tail.replace("_adaptive", "") or 0)
    if model_name.startswith("fenwick_order"):
        return float(model_name.removeprefix("fenwick_order") or 0)
    return 0.0


def _candidate_prior_table() -> dict[str, tuple[float, float]]:
    return {
        "order0": (0.10, 0.95),
        "order0_adaptive": (0.22, 0.92),
        "order1": (0.30, 0.84),
        "order2": (0.36, 0.76),
        "order3": (0.41, 0.68),
        "ppm_lite": (0.63, 0.46),
        "ppm_z": (0.72, 0.32),
        "fenwick_order0": (0.28, 0.90),
        "fenwick_order1": (0.40, 0.78),
        "fenwick_order2": (0.46, 0.66),
        "ppm_d": (0.68, 0.28),
        "ppm_star": (0.75, 0.18),
        "lz77": (0.44, 0.56),
        "lz78": (0.38, 0.52),
        "cmix": (0.82, 0.10),
        "fxcmix": (0.86, 0.08),
        "glibc_rand_byte": (0.02, 0.99),
    }


def _candidate_descriptor_matrix(candidate_names: list[str]) -> NDArray[np.float32]:
    priors = _candidate_prior_table()
    families = ["order", "fenwick", "ppm", "lz", "cmix", "random", "other"]
    family_index = {name: idx for idx, name in enumerate(families)}
    num_candidates = len(candidate_names)
    descriptors: list[NDArray[np.float32]] = []

    for candidate_index, candidate_name in enumerate(candidate_names):
        one_hot = np.zeros(num_candidates, dtype=np.float32)
        one_hot[candidate_index] = 1.0

        family = _model_family_name(candidate_name)
        family_one_hot = np.zeros(len(families), dtype=np.float32)
        family_one_hot[family_index[family]] = 1.0

        ratio_prior, speed_prior = priors.get(candidate_name, (0.0, 0.0))
        descriptor = np.concatenate(
            [
                one_hot,
                family_one_hot,
                np.asarray(
                    [
                        candidate_index / max(1, num_candidates - 1),
                        _model_order_value(candidate_name) / 8.0,
                        1.0 if "adaptive" in candidate_name else 0.0,
                        ratio_prior,
                        speed_prior,
                    ],
                    dtype=np.float32,
                ),
            ]
        )
        descriptors.append(descriptor.astype(np.float32))

    return np.stack(descriptors).astype(np.float32)


def _graded_relevance_from_costs(costs: NDArray[np.float32]) -> NDArray[np.float32]:
    order = np.argsort(costs)
    relevance = np.zeros_like(costs, dtype=np.float32)
    for gain, model_index in enumerate(order[::-1]):
        relevance[model_index] = float(gain)
    return relevance


def _build_ranking_examples(
    context_features: NDArray[np.float32],
    costs: NDArray[np.float32],
    candidate_names: list[str],
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.uint32], NDArray[np.float32]]:
    candidate_descriptors = _candidate_descriptor_matrix(candidate_names)
    n_chunks, n_candidates = costs.shape
    rows = np.repeat(context_features, n_candidates, axis=0)
    tiled_descriptors = np.tile(candidate_descriptors, (n_chunks, 1))
    features = np.concatenate([rows, tiled_descriptors], axis=1).astype(np.float32)

    relevance_rows: list[NDArray[np.float32]] = []
    flat_costs: list[NDArray[np.float32]] = []
    qid = np.repeat(np.arange(n_chunks, dtype=np.uint32), n_candidates)
    for row_costs in costs:
        relevance_rows.append(_graded_relevance_from_costs(row_costs))
        flat_costs.append(row_costs.astype(np.float32))

    relevance = np.concatenate(relevance_rows).astype(np.float32)
    flat_cost_array = np.concatenate(flat_costs).astype(np.float32)
    return features, relevance, qid, flat_cost_array


def _dcg_at_k(relevance: NDArray[np.float32], ranking: NDArray[np.int64], k: int) -> float:
    if k <= 0:
        return 0.0
    topk = ranking[:k]
    gains = (2.0 ** relevance[topk]) - 1.0
    discounts = 1.0 / np.log2(np.arange(2, 2 + len(topk), dtype=np.float32))
    return float(np.sum(gains * discounts))


def _evaluate_ranker_predictions(
    scores: NDArray[np.float32],
    costs: NDArray[np.float32],
    top_k: int,
) -> dict[str, float]:
    actual_best = np.argmin(costs, axis=1)
    predicted_order = np.argsort(scores, axis=1)[:, ::-1]
    predicted_best = predicted_order[:, 0]

    ndcg1 = []
    ndcgk = []
    regrets = []
    topk_hits = []
    family_confusions = 0.0

    for row_index in range(len(costs)):
        relevance = _graded_relevance_from_costs(costs[row_index])
        best_order = np.argsort(relevance)[::-1]
        ideal_dcg1 = _dcg_at_k(relevance, best_order, 1)
        ideal_dcgk = _dcg_at_k(relevance, best_order, top_k)
        pred_order = predicted_order[row_index]
        ndcg1.append(_dcg_at_k(relevance, pred_order, 1) / max(ideal_dcg1, 1e-6))
        ndcgk.append(_dcg_at_k(relevance, pred_order, top_k) / max(ideal_dcgk, 1e-6))
        regrets.append(costs[row_index, predicted_best[row_index]] - np.min(costs[row_index]))
        topk_hits.append(float(actual_best[row_index] in pred_order[:top_k]))

    return {
        "top1_accuracy": float(np.mean(actual_best == predicted_best)),
        f"top{top_k}_hit_rate": float(np.mean(topk_hits)),
        "oracle_regret": float(np.mean(regrets)),
        "median_regret": float(np.median(regrets)),
        "ndcg@1": float(np.mean(ndcg1)),
        f"ndcg@{top_k}": float(np.mean(ndcgk)),
        "family_confusion_placeholder": family_confusions,
    }


def _learning_rate_schedule(
    round_index: int,
    total_rounds: int,
    learning_rate: float,
    warmup_rounds: int,
    final_lr_factor: float,
) -> float:
    if warmup_rounds > 0 and round_index < warmup_rounds:
        return learning_rate * max(0.1, (round_index + 1) / max(1, warmup_rounds))

    progress = (round_index - warmup_rounds) / float(max(1, total_rounds - warmup_rounds))
    cosine = 0.5 * (1.0 + np.cos(np.pi * min(max(progress, 0.0), 1.0)))
    return learning_rate * max(final_lr_factor, final_lr_factor + (1.0 - final_lr_factor) * cosine)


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
    chain_source: str,
    feature_mode: str,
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
            "chain_source": chain_source,
            "feature_mode": feature_mode,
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
) -> tuple[NDArray[np.float32], NDArray[np.float32] | None, NDArray[np.float32], str]:
    if not RUST_BINDINGS_AVAILABLE:
        raise RuntimeError("tai_p1_py is required for empirical XGBoost training")

    chunk, candidate_attr_names, objective, transform_mode = args
    local_tai_p1_py = __import__("tai_p1_py")
    kinds = [getattr(local_tai_p1_py.PyModelKind, name) for name in candidate_attr_names]
    raw_features = np.asarray(local_tai_p1_py.compute_mlp_features(chunk), dtype=np.float32)
    transformed_chunk, transform_kinds, transform_name = _select_chunk_payload(
        local_tai_p1_py,
        chunk,
        transform_mode,
    )
    transformed_features = (
        None
        if transform_mode == "raw"
        else np.asarray(local_tai_p1_py.compute_mlp_features(transformed_chunk), dtype=np.float32)
    )
    results = local_tai_p1_py.evaluate_models(chunk, kinds, transform_kinds, True)
    costs = _score_results(results, objective)
    return raw_features, transformed_features, costs, transform_name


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
    chain_source: str,
    feature_mode: str,
) -> tuple[NDArray[np.float32], NDArray[np.float32], dict[str, int], dict[str, int]]:
    if chain_source == "oracle":
        raise ValueError(
            "chain_source='oracle' requires --chunk-labels-dir because exhaustive chain labels are unavailable in direct corpus mode"
        )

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
        chain_source,
        feature_mode,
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

    raw_features = np.stack([row[0] for row in rows]).astype(np.float32)
    transformed_features = (
        None
        if transform_mode == "raw"
        else np.stack([row[1] for row in rows if row[1] is not None]).astype(np.float32)
    )
    features = _combine_context_features(raw_features, transformed_features, feature_mode)
    costs = np.stack([row[2] for row in rows]).astype(np.float32)
    winners = np.argmin(costs, axis=1)
    winner_histogram = {
        candidate_names[index]: int(np.sum(winners == index))
        for index in range(len(candidate_names))
    }
    transform_histogram: dict[str, int] = {}
    for _, _, _, transform_name in rows:
        transform_histogram[transform_name] = transform_histogram.get(transform_name, 0) + 1

    cache_dir.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as handle:
        pickle.dump(
            {
                "features": features,
                "raw_features": raw_features,
                "transformed_features": transformed_features,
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
    chain_source: str,
    feature_mode: str,
    rank_objective: str,
) -> str:
    return "_".join(
        [
            "xgb_empirical",
            f"nest-{n_estimators}",
            f"d-{max_depth}",
            f"lr-{learning_rate:g}".replace(".", "p"),
            f"obj-{objective}",
            f"blk-{block_size}",
            f"chain-{chain_source}",
            f"feat-{feature_mode.replace('+', '_').replace('-', '_')}",
            rank_objective.replace(":", "-"),
        ]
    )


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
    chain_source = _normalize_chain_source(chain_source)
    feature_mode = _normalize_feature_mode(feature_mode)
    rank_objective = rank_objective.strip().lower()
    if rank_objective not in {"rank:pairwise", "rank:ndcg", "rank:map"}:
        raise ValueError("rank_objective must be one of: rank:pairwise, rank:ndcg, rank:map")
    eta_schedule = eta_schedule.strip().lower()
    if eta_schedule not in {"constant", "warmup-cosine", "cosine"}:
        raise ValueError("eta_schedule must be one of: constant, warmup-cosine")
    if eta_schedule == "cosine":
        eta_schedule = "warmup-cosine"
    xgb_backend = _resolve_xgb_training_backend(device)
    model_base_name = _build_model_base_name(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        objective=objective,
        block_size=block_size,
        chain_source=chain_source,
        feature_mode=feature_mode,
        rank_objective=rank_objective,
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
                "chain_source": chain_source,
                "feature_mode": feature_mode,
                "rank_objective": rank_objective,
                "eta_schedule": eta_schedule,
                "warmup_round_fraction": warmup_round_fraction,
                "final_lr_factor": final_lr_factor,
                "early_stopping_rounds": early_stopping_rounds,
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
        print(f"  Chain source: {chain_source}")
        print(f"  Feature mode: {feature_mode}")
        print(f"  XGBoost backend: {xgb_backend}")
        features, costs, winner_histogram, transform_histogram, dataset_metadata = (
            load_xgboost_chunk_label_dataset(
                chunk_labels_dir,
                transform_mode=transform_mode,
                feature_mode=feature_mode,
                chain_source=chain_source,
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
        print(f"  Chain source: {chain_source}")
        print(f"  Feature mode: {feature_mode}")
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
            chain_source=chain_source,
            feature_mode=feature_mode,
        )

    x_train, y_train, x_val, y_val = _split_train_validation(features, costs, validation_ratio)
    top_k = max(1, min(top_k, len(candidate_names)))
    rank_train_x, rank_train_y, _rank_train_qid, _train_flat_costs = _build_ranking_examples(
        x_train,
        y_train,
        candidate_names,
    )

    train_group_sizes = np.full(len(x_train), len(candidate_names), dtype=np.uint32)
    dtrain = xgb.DMatrix(rank_train_x, label=rank_train_y)
    dtrain.set_group(train_group_sizes)

    evals: list[tuple[xgb.DMatrix, str]] = []
    dval: xgb.DMatrix | None = None
    validation_scores = np.zeros((len(x_val), len(candidate_names)), dtype=np.float32)
    if len(x_val) > 0:
        rank_val_x, rank_val_y, _rank_val_qid, _val_flat_costs = _build_ranking_examples(
            x_val,
            y_val,
            candidate_names,
        )
        val_group_sizes = np.full(len(x_val), len(candidate_names), dtype=np.uint32)
        dval = xgb.DMatrix(rank_val_x, label=rank_val_y)
        dval.set_group(val_group_sizes)
        evals.append((dval, "valid"))

    params: dict[str, object] = {
        "objective": rank_objective,
        "max_depth": max_depth,
        "eta": learning_rate,
        "verbosity": 0,
        "seed": 42,
        "eval_metric": ["ndcg@1", f"ndcg@{top_k}"],
        "lambdarank_pair_method": "mean",
        "lambdarank_num_pair_per_sample": max(1, min(8, len(candidate_names) - 1)),
        **xgb_backend,
    }
    if xgb_backend.get("tree_method") == "hist":
        params.setdefault("max_bin", 256)

    callbacks: list[object] = []
    if eta_schedule != "constant" and hasattr(xgb.callback, "LearningRateScheduler"):
        warmup_rounds = max(1, int(n_estimators * warmup_round_fraction))
        callbacks.append(
            xgb.callback.LearningRateScheduler(
                lambda round_index: _learning_rate_schedule(
                    round_index,
                    n_estimators,
                    learning_rate,
                    warmup_rounds,
                    final_lr_factor,
                )
            )
        )

    print(
        f"  Training single XGBoost ranker ({rank_objective}) with {len(candidate_names)} candidates, "
        f"context_dim={features.shape[1]}, rows={len(rank_train_x):,}"
    )
    booster = xgb.train(
        params,
        dtrain,
        num_boost_round=n_estimators,
        evals=evals,
        callbacks=callbacks,
        early_stopping_rounds=early_stopping_rounds if len(evals) > 0 else None,
        verbose_eval=False,
    )

    model_paths: dict[str, Path] = {}
    model_path = output_dir / "xgb_ranker.json"
    booster.save_model(str(model_path))
    model_paths["ranker"] = model_path

    validation_metrics: dict[str, float] = {}
    if dval is not None:
        validation_scores = booster.predict(dval).reshape(len(x_val), len(candidate_names))
        validation_metrics = _evaluate_ranker_predictions(validation_scores, y_val, top_k)
        print(
            "Validation: "
            f"top1={validation_metrics['top1_accuracy']:.3f} "
            f"top{top_k}={validation_metrics[f'top{top_k}_hit_rate']:.3f} "
            f"regret={validation_metrics['oracle_regret']:.4f} "
            f"ndcg@1={validation_metrics['ndcg@1']:.4f} "
            f"ndcg@{top_k}={validation_metrics[f'ndcg@{top_k}']:.4f}"
        )

    candidate_descriptor_dim = int(_candidate_descriptor_matrix(candidate_names).shape[1])

    metadata = {
        "mode": "empirical-models",
        "selector_type": "ranker",
        "feature_dim": int(features.shape[1] + candidate_descriptor_dim),
        "context_feature_dim": int(features.shape[1]),
        "candidate_feature_dim": candidate_descriptor_dim,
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
        "transform_mode": transform_mode,
        "chain_source": chain_source,
        "feature_mode": feature_mode,
        "rank_objective": rank_objective,
        "eta_schedule": eta_schedule,
        "warmup_round_fraction": warmup_round_fraction,
        "final_lr_factor": final_lr_factor,
        "early_stopping_rounds": early_stopping_rounds,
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
        "num_candidate_rows": int(len(rank_train_x) + (len(x_val) * len(candidate_names))),
        "winner_histogram": winner_histogram,
        "validation_metrics": validation_metrics,
        "model_base_name": model_base_name,
        "model_filename": model_path.name,
    }
    metadata_path = output_dir / f"{model_base_name}_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2))

    if use_wandb:
        wandb.log(
            {
                "num_samples": len(features),
                "num_transform_chains": len(transform_histogram),
                "context_feature_dim": int(features.shape[1]),
                "candidate_feature_dim": candidate_descriptor_dim,
                **validation_metrics,
            }
        )
        wandb.finish()

    print(f"Saved empirical XGBoost metadata to {metadata_path}")
    return model_paths
