"""Offline chunk labeling and analysis for transform-chain/model supervision.

This module builds a chunk-level supervision dataset by evaluating every
transform-chain/model pair for each chunk and then derives analysis artifacts
that can be used to validate future learned transform and model selectors.
"""

from __future__ import annotations

import json
import os
import re
import sys
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_selection import mutual_info_classif
from tqdm import tqdm

from ml.features import extract_features
from ml.sampler import SKIP_TRAINING_ARTIFACT_SUFFIXES, corpus_file_is_candidate
from ml.train_learned_reorder import (
    chain_names_for_domain,
    chain_recipes_for_domain,
    decode_image_native_sample,
    transform_kinds_for_actions,
)
from ml.xgboost_empirical import EMPIRICAL_MODEL_SPECS

try:
    import tai_p1_py

    RUST_BINDINGS_AVAILABLE = True
except ImportError:
    tai_p1_py: Any | None = None
    RUST_BINDINGS_AVAILABLE = False

if TYPE_CHECKING:
    from numpy.typing import NDArray


REORDER_FEATURE_NAMES: list[str] = [
    "entropy_norm",
    "run_byte_ratio",
    "hist_std_norm",
    "bigram_std_norm",
    "ascii_ratio",
    "bwt_benefit_estimate",
    "zero_density",
    "high_byte_density",
    "unique_byte_ratio",
    "repeated_byte_ratio",
    "first_byte_norm",
    "last_byte_norm",
    "hist_bin_0_63",
    "hist_bin_64_127",
    "hist_bin_128_191",
    "hist_bin_192_255",
    "hist_subbin_0_31",
    "hist_subbin_32_63",
    "hist_subbin_64_95",
    "hist_subbin_96_127",
    "hist_subbin_128_159",
    "hist_subbin_160_191",
    "hist_subbin_192_223",
    "hist_subbin_224_255",
    "longest_run_ratio",
    "unique_byte_ratio_dup",
    "byte_mean_norm",
    "byte_std_norm",
    "byte_min_norm",
    "byte_max_norm",
    "log_size_norm",
    "run_count_ratio",
    "h1_entropy_norm",
    "h2_entropy_norm",
]

RAW_REORDER_COLUMNS: list[str] = [f"raw_mlp_{name}" for name in REORDER_FEATURE_NAMES]
TRANSFORMED_REORDER_COLUMNS: list[str] = [
    f"transformed_mlp_{name}" for name in REORDER_FEATURE_NAMES
]
SELECTOR_REORDER_COLUMNS: list[str] = [
    f"selector_mlp_{name}" for name in REORDER_FEATURE_NAMES
]

COARSE_FEATURE_COLUMNS: list[str] = [
    "raw_entropy",
    "raw_histogram_variance",
    "raw_run_density",
    "raw_zero_density",
    "raw_bwt_benefit_estimate",
    "raw_text_ratio",
    "raw_repetition_ratio",
]

FEATURE_ASSOCIATION_COLUMNS: list[str] = COARSE_FEATURE_COLUMNS + RAW_REORDER_COLUMNS
PROFILE_FEATURE_COLUMNS: list[str] = [
    "raw_entropy",
    "raw_run_density",
    "raw_zero_density",
    "raw_text_ratio",
    "raw_repetition_ratio",
    "objective_best_bits_per_byte",
    "objective_gain_vs_entropy_chain_bits_per_byte",
]

IMAGE_NATIVE_MODEL_SPECS: list[tuple[str, str]] = [
    ("order0_adaptive", "Order0Adaptive"),
    ("fenwick_order0", "FenwickOrder0"),
    ("order1", "Order1"),
    ("fenwick_order1", "FenwickOrder1"),
    ("order2", "Order2"),
    ("fenwick_order2", "FenwickOrder2"),
    ("order3", "Order3"),
    ("ppm_lite", "PpmLite"),
    ("ppm_z", "PpmZ"),
]


def _normalize_domain(domain: str) -> str:
    normalized = domain.strip().lower()
    if normalized not in {"text", "image", "random"}:
        raise ValueError("domain must be one of: text, image, random")
    return normalized


def _normalize_objective(objective: str) -> str:
    normalized = objective.strip().lower()
    if normalized not in {"balanced", "ratio", "speed"}:
        raise ValueError("objective must be one of: balanced, ratio, speed")
    return normalized


def _gil_enabled() -> bool:
    fn = getattr(sys, "_is_gil_enabled", None)
    if fn is None:
        return True
    return bool(fn())


def _effective_parallel_mode(mode: str) -> str:
    normalized = mode.strip().lower()
    if normalized in {"thread", "threads", "t"}:
        return "thread"
    if normalized in {"process", "processes", "p"}:
        return "process"
    if normalized in {"auto", ""}:
        return "thread" if not _gil_enabled() else "process"
    raise ValueError("parallel_mode must be one of: auto, thread, process")


def _default_workers(num_tasks: int) -> int:
    cpu_count = os.cpu_count() or 4
    return max(1, min(64, cpu_count, max(1, num_tasks)))


def _snake_case(name: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


def _enum_name(value: object) -> str:
    name = getattr(value, "name", None)
    if name is None:
        return str(value)
    return str(name)


def _candidate_models(local_tai_p1_py: Any, domain: str) -> tuple[list[str], list[Any]]:
    specs = EMPIRICAL_MODEL_SPECS
    if domain == "random":
        specs = EMPIRICAL_MODEL_SPECS
    elif domain == "image":
        specs = IMAGE_NATIVE_MODEL_SPECS

    candidate_names = [name for name, _ in specs]
    candidate_kinds = [getattr(local_tai_p1_py.PyModelKind, attr_name) for _, attr_name in specs]
    return candidate_names, candidate_kinds


def _normalize_minmax(values: NDArray[np.float32]) -> NDArray[np.float32]:
    if values.size == 0:
        return values
    vmin = float(np.min(values))
    vmax = float(np.max(values))
    if abs(vmax - vmin) < 1e-9:
        return np.zeros_like(values)
    return (values - vmin) / (vmax - vmin)


def _score_results(results: list[Any], objective: str) -> NDArray[np.float32]:
    failure_penalty = 1e6
    bits_per_byte = np.array(
        [
            float(result.bits_per_byte)
            if bool(result.lossless) and getattr(result, "error", None) is None
            else failure_penalty
            for result in results
        ],
        dtype=np.float32,
    )
    time_density = np.array(
        [
            (float(result.compression_time_ms) + float(result.decompression_time_ms))
            / max(float(result.original_size), 1.0)
            if bool(result.lossless) and getattr(result, "error", None) is None
            else failure_penalty
            for result in results
        ],
        dtype=np.float32,
    )

    if objective == "ratio":
        return bits_per_byte
    if objective == "speed":
        return time_density
    return (
        0.75 * _normalize_minmax(bits_per_byte)
        + 0.25 * _normalize_minmax(time_density)
        + (bits_per_byte >= failure_penalty).astype(np.float32) * failure_penalty
    ).astype(np.float32)


def _discover_corpus_files(corpus_dir: Path, max_docs: int | None) -> list[Path]:
    corpus_files: list[Path] = []
    for path in sorted(corpus_dir.rglob("*")):
        if corpus_file_is_candidate(path, SKIP_TRAINING_ARTIFACT_SUFFIXES):
            corpus_files.append(path)
            if max_docs is not None and len(corpus_files) >= max_docs:
                break
    return corpus_files


def _load_image_native_sample(path: Path) -> bytes | None:
    try:
        data = path.read_bytes()
    except OSError:
        return None

    try:
        sample = decode_image_native_sample(data)
    except Exception:
        return None

    return sample


def _build_chunk_tasks(
    corpus_dir: Path,
    domain: str,
    block_size: int,
    min_chunk_size: int,
    max_docs: int | None,
    max_chunks: int | None,
) -> list[tuple[str, str, str, int, int, bytes]]:
    corpus_files = _discover_corpus_files(corpus_dir, max_docs)
    chunk_tasks: list[tuple[str, str, str, int, int, bytes]] = []

    for path in tqdm(corpus_files, desc="Chunking corpus", unit="file"):
        relative_path = str(path.relative_to(corpus_dir))
        file_name = path.name
        parent_dir = str(path.parent.relative_to(corpus_dir)) if path.parent != corpus_dir else "."

        if domain == "image":
            sample = _load_image_native_sample(path)
            if sample is None or len(sample) < min_chunk_size:
                continue
            chunk_tasks.append((relative_path, file_name, parent_dir, 0, 0, sample))
            continue

        try:
            data = path.read_bytes()
        except OSError:
            continue

        for chunk_index, start in enumerate(range(0, len(data), block_size)):
            chunk = data[start : start + block_size]
            if len(chunk) < min_chunk_size:
                continue
            chunk_tasks.append((relative_path, file_name, parent_dir, chunk_index, start, chunk))

    if max_chunks is not None and len(chunk_tasks) > max_chunks:
        rng = np.random.default_rng(42)
        by_path: dict[str, list[int]] = {}
        for task_index, task in enumerate(chunk_tasks):
            by_path.setdefault(task[0], []).append(task_index)

        chosen_indices: set[int] = set()
        for indices in by_path.values():
            if len(chosen_indices) >= max_chunks:
                break
            chosen_indices.add(int(rng.choice(indices)))

        if len(chosen_indices) < max_chunks:
            remaining = sorted(set(range(len(chunk_tasks))) - chosen_indices)
            need = min(max_chunks - len(chosen_indices), len(remaining))
            if need > 0:
                extra = rng.choice(remaining, size=need, replace=False)
                chosen_indices.update(int(index) for index in np.atleast_1d(extra))

        chunk_tasks = [chunk_tasks[index] for index in sorted(chosen_indices)]

    return chunk_tasks


def _feature_mapping(prefix: str, vector: Iterable[float]) -> dict[str, float]:
    if prefix == "raw":
        columns = RAW_REORDER_COLUMNS
    elif prefix == "selector":
        columns = SELECTOR_REORDER_COLUMNS
    else:
        columns = TRANSFORMED_REORDER_COLUMNS
    return {column: float(value) for column, value in zip(columns, vector, strict=False)}


def _chunk_identifier(relative_path: str, chunk_index: int, chunk_offset: int) -> str:
    return f"{relative_path}::{chunk_index:05d}@{chunk_offset}"


def _valid_pair_rank(row: dict[str, Any]) -> tuple[float, float, float, int, int]:
    return (
        float(row["objective_score"]),
        float(row["bits_per_byte"]),
        float(row["compression_time_ms"] + row["decompression_time_ms"]),
        int(row["transform_chain_index"]),
        int(row["model_index"]),
    )


def _transform_signature(kinds: Iterable[object]) -> tuple[str, ...]:
    return tuple(_enum_name(kind) for kind in kinds)


def _chain_rank(row: dict[str, Any]) -> tuple[float, float, float, int]:
    return (
        float(row["best_objective_score"]),
        float(row["best_bits_per_byte"]),
        float(row["best_total_time_ms"]),
        int(row["transform_chain_index"]),
    )


def _chunk_row_from_metrics(
    relative_path: str,
    file_name: str,
    parent_dir: str,
    chunk_index: int,
    chunk_offset: int,
    chunk_size: int,
    raw_summary: Any,
    raw_vector: NDArray[np.float32],
    best_pair_row: dict[str, Any],
    entropy_best_chain_row: dict[str, Any],
    selector_chain_index: int,
    selector_chain_name: str,
    selector_vector: NDArray[np.float32],
    selector_best_pair_row: dict[str, Any],
    num_pairs: int,
    num_valid_pairs: int,
) -> dict[str, Any]:
    best_pair_chain_name = str(best_pair_row["transform_chain_name"])
    entropy_best_chain_name = str(entropy_best_chain_row["transform_chain_name"])

    chunk_row: dict[str, Any] = {
        "chunk_id": _chunk_identifier(relative_path, chunk_index, chunk_offset),
        "corpus_path": relative_path,
        "file_name": file_name,
        "parent_dir": parent_dir,
        "chunk_index": int(chunk_index),
        "chunk_offset": int(chunk_offset),
        "chunk_size": int(chunk_size),
        "raw_block_type": raw_summary["block_type"].name,
        "raw_entropy": float(raw_summary["entropy"]),
        "raw_histogram_variance": float(raw_summary["histogram_variance"]),
        "raw_run_density": float(raw_summary["run_density"]),
        "raw_zero_density": float(raw_summary["zero_density"]),
        "raw_bwt_benefit_estimate": float(raw_summary["bwt_benefit_estimate"]),
        "raw_text_ratio": float(raw_summary["text_ratio"]),
        "raw_repetition_ratio": float(raw_summary["repetition_ratio"]),
        "objective_best_chain_index": int(best_pair_row["transform_chain_index"]),
        "objective_best_chain_name": best_pair_chain_name,
        "objective_best_model_index": int(best_pair_row["model_index"]),
        "objective_best_model_name": str(best_pair_row["model_name"]),
        "objective_best_score": float(best_pair_row["objective_score"]),
        "objective_best_bits_per_byte": float(best_pair_row["bits_per_byte"]),
        "objective_best_ratio": float(best_pair_row["compression_ratio"]),
        "objective_best_compressed_size": int(best_pair_row["compressed_size"]),
        "objective_best_total_time_ms": float(
            best_pair_row["compression_time_ms"] + best_pair_row["decompression_time_ms"]
        ),
        "objective_best_transformed_entropy": float(best_pair_row["transformed_entropy"]),
        "entropy_best_chain_index": int(entropy_best_chain_row["transform_chain_index"]),
        "entropy_best_chain_name": entropy_best_chain_name,
        "entropy_best_chain_entropy": float(entropy_best_chain_row["transformed_entropy"]),
        "entropy_chain_best_model_name": str(entropy_best_chain_row["best_model_name"]),
        "entropy_chain_best_score": float(entropy_best_chain_row["best_objective_score"]),
        "entropy_chain_best_bits_per_byte": float(entropy_best_chain_row["best_bits_per_byte"]),
        "entropy_chain_best_total_time_ms": float(entropy_best_chain_row["best_total_time_ms"]),
        "objective_chain_matches_entropy_chain": bool(
            best_pair_chain_name == entropy_best_chain_name
        ),
        "objective_gain_vs_entropy_chain_bits_per_byte": float(
            entropy_best_chain_row["best_bits_per_byte"] - best_pair_row["bits_per_byte"]
        ),
        "objective_gain_vs_entropy_chain_score": float(
            entropy_best_chain_row["best_objective_score"] - best_pair_row["objective_score"]
        ),
        "selector_chain_index": int(selector_chain_index),
        "selector_chain_name": selector_chain_name,
        "selector_chain_in_catalog": bool(selector_chain_index >= 0),
        "selector_best_model_index": int(selector_best_pair_row["model_index"]),
        "selector_best_model_name": str(selector_best_pair_row["model_name"]),
        "selector_best_score": float(selector_best_pair_row["objective_score"]),
        "selector_best_bits_per_byte": float(selector_best_pair_row["bits_per_byte"]),
        "selector_best_ratio": float(selector_best_pair_row["compression_ratio"]),
        "selector_best_compressed_size": int(selector_best_pair_row["compressed_size"]),
        "selector_best_total_time_ms": float(
            selector_best_pair_row["compression_time_ms"]
            + selector_best_pair_row["decompression_time_ms"]
        ),
        "selector_best_transformed_entropy": float(selector_best_pair_row["transformed_entropy"]),
        "selector_matches_objective_chain": bool(
            selector_chain_name == best_pair_chain_name
        ),
        "selector_regret_bits_per_byte": float(
            selector_best_pair_row["bits_per_byte"] - best_pair_row["bits_per_byte"]
        ),
        "selector_regret_score": float(
            selector_best_pair_row["objective_score"] - best_pair_row["objective_score"]
        ),
        "num_pair_evaluations": int(num_pairs),
        "num_valid_pair_evaluations": int(num_valid_pairs),
    }
    chunk_row.update(_feature_mapping("raw", raw_vector))
    chunk_row.update(_feature_mapping("selector", selector_vector))
    return chunk_row


def _evaluate_chunk_grid(
    task: tuple[str, str, str, int, int, bytes],
    domain: str,
    objective: str,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    if not RUST_BINDINGS_AVAILABLE:
        raise RuntimeError("tai_p1_py is required. Install it with maturin develop.")

    relative_path, file_name, parent_dir, chunk_index, chunk_offset, chunk = task
    local_tai_p1_py = __import__("tai_p1_py")

    raw_summary = extract_features(chunk)
    raw_vector = np.asarray(local_tai_p1_py.compute_mlp_features(chunk), dtype=np.float32)
    candidate_names, candidate_kinds = _candidate_models(local_tai_p1_py, domain)
    chain_names = chain_names_for_domain(domain)
    chain_recipes = chain_recipes_for_domain(domain)
    chunk_id = _chunk_identifier(relative_path, chunk_index, chunk_offset)
    catalog_signatures = {
        _transform_signature(transform_kinds_for_actions(actions)): index
        for index, actions in enumerate(chain_recipes)
    }

    selector_selected = local_tai_p1_py.select_transform_chain(chunk)
    selector_transform_kinds = list(selector_selected.transform_kinds)
    selector_transform_kind_names = [_enum_name(kind) for kind in selector_transform_kinds]
    selector_signature = tuple(selector_transform_kind_names)
    selector_chain_index = int(catalog_signatures.get(selector_signature, -1))
    selector_chain_name = (
        "identity"
        if not selector_transform_kind_names
        else "selector_" + "_".join(_snake_case(name) for name in selector_transform_kind_names)
    )
    selector_transformed_bytes = bytes(selector_selected.data)
    selector_metadata_size = int(sum(int(size) for size in selector_selected.metadata_sizes))
    selector_summary = extract_features(selector_transformed_bytes)
    selector_vector = np.asarray(
        local_tai_p1_py.compute_mlp_features(selector_transformed_bytes),
        dtype=np.float32,
    )
    selector_results: list[Any] = local_tai_p1_py.evaluate_models(
        chunk,
        candidate_kinds,
        selector_transform_kinds or None,
        True,
    )
    selector_scores = _score_results(selector_results, objective)

    chain_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []
    best_pair_row: dict[str, Any] | None = None
    best_pair_rank: tuple[float, float, float, int, int] | None = None
    entropy_best_chain_row: dict[str, Any] | None = None
    selector_best_pair_row: dict[str, Any] | None = None
    selector_best_pair_rank: tuple[float, float, float, int, int] | None = None

    for transform_chain_index, (transform_chain_name, actions) in enumerate(
        zip(chain_names, chain_recipes, strict=True)
    ):
        transform_kinds = transform_kinds_for_actions(actions)
        transform_kind_names = [_enum_name(kind) for kind in transform_kinds]

        if transform_kinds:
            transformed = local_tai_p1_py.apply_transforms(chunk, transform_kinds)
            transformed_bytes = bytes(transformed.data)
            metadata_size = int(sum(int(size) for size in transformed.metadata_sizes))
        else:
            transformed_bytes = chunk
            metadata_size = 0

        transformed_summary = extract_features(transformed_bytes)
        transformed_vector = np.asarray(
            local_tai_p1_py.compute_mlp_features(transformed_bytes),
            dtype=np.float32,
        )

        results: list[Any] = local_tai_p1_py.evaluate_models(
            chunk,
            candidate_kinds,
            transform_kinds or None,
            True,
        )
        objective_scores = _score_results(results, objective)

        best_chain_pair_row: dict[str, Any] | None = None
        best_chain_pair_rank: tuple[float, float, float, int, int] | None = None
        valid_model_count = 0

        for model_index, (model_name, result, objective_score) in enumerate(
            zip(candidate_names, results, objective_scores, strict=True)
        ):
            pair_row: dict[str, Any] = {
                "chunk_id": chunk_id,
                "corpus_path": relative_path,
                "chunk_index": int(chunk_index),
                "chunk_offset": int(chunk_offset),
                "chunk_size": int(len(chunk)),
                "transform_chain_index": int(transform_chain_index),
                "transform_chain_name": transform_chain_name,
                "transform_actions": "identity" if not actions else "|".join(transform_kind_names),
                "model_index": int(model_index),
                "model_name": model_name,
                "objective_score": float(objective_score),
                "compressed_size": int(result.compressed_size),
                "compression_ratio": float(result.ratio),
                "bits_per_byte": float(result.bits_per_byte),
                "compression_time_ms": float(result.compression_time_ms),
                "decompression_time_ms": float(result.decompression_time_ms),
                "lossless": bool(result.lossless),
                "error": getattr(result, "error", None),
                "transformed_entropy": float(transformed_summary["entropy"]),
                "metadata_size": int(metadata_size),
                "is_runtime_selector_chain": False,
            }
            pair_rows.append(pair_row)

            if pair_row["lossless"] and pair_row["error"] is None:
                valid_model_count += 1

            pair_rank = _valid_pair_rank(pair_row)
            if best_chain_pair_rank is None or pair_rank < best_chain_pair_rank:
                best_chain_pair_rank = pair_rank
                best_chain_pair_row = pair_row
            if best_pair_rank is None or pair_rank < best_pair_rank:
                best_pair_rank = pair_rank
                best_pair_row = pair_row

        if best_chain_pair_row is None:
            best_chain_pair_row = pair_rows[-1]

        chain_row: dict[str, Any] = {
            "chunk_id": chunk_id,
            "corpus_path": relative_path,
            "chunk_index": int(chunk_index),
            "chunk_offset": int(chunk_offset),
            "chunk_size": int(len(chunk)),
            "transform_chain_index": int(transform_chain_index),
            "transform_chain_name": transform_chain_name,
            "transform_actions": "identity" if not actions else "|".join(transform_kind_names),
            "metadata_size": int(metadata_size),
            "transformed_size": int(len(transformed_bytes)),
            "transformed_entropy": float(transformed_summary["entropy"]),
            "transformed_histogram_variance": float(transformed_summary["histogram_variance"]),
            "transformed_run_density": float(transformed_summary["run_density"]),
            "transformed_zero_density": float(transformed_summary["zero_density"]),
            "transformed_text_ratio": float(transformed_summary["text_ratio"]),
            "transformed_repetition_ratio": float(transformed_summary["repetition_ratio"]),
            "best_model_index": int(best_chain_pair_row["model_index"]),
            "best_model_name": str(best_chain_pair_row["model_name"]),
            "best_objective_score": float(best_chain_pair_row["objective_score"]),
            "best_bits_per_byte": float(best_chain_pair_row["bits_per_byte"]),
            "best_ratio": float(best_chain_pair_row["compression_ratio"]),
            "best_compressed_size": int(best_chain_pair_row["compressed_size"]),
            "best_total_time_ms": float(
                best_chain_pair_row["compression_time_ms"]
                + best_chain_pair_row["decompression_time_ms"]
            ),
            "valid_model_count": int(valid_model_count),
            "is_runtime_selector_chain": False,
        }
        chain_row.update(_feature_mapping("transformed", transformed_vector))
        chain_rows.append(chain_row)

        if entropy_best_chain_row is None or float(chain_row["transformed_entropy"]) < float(
            entropy_best_chain_row["transformed_entropy"]
        ):
            entropy_best_chain_row = chain_row

    if best_pair_row is None or entropy_best_chain_row is None:
        raise RuntimeError(f"No evaluation rows produced for chunk {chunk_id}")

    selector_valid_model_count = 0
    for model_index, (model_name, result, objective_score) in enumerate(
        zip(candidate_names, selector_results, selector_scores, strict=True)
    ):
        selector_pair_row: dict[str, Any] = {
            "chunk_id": chunk_id,
            "corpus_path": relative_path,
            "chunk_index": int(chunk_index),
            "chunk_offset": int(chunk_offset),
            "chunk_size": int(len(chunk)),
            "transform_chain_index": int(selector_chain_index),
            "transform_chain_name": selector_chain_name,
            "transform_actions": "identity"
            if not selector_transform_kind_names
            else "|".join(selector_transform_kind_names),
            "model_index": int(model_index),
            "model_name": model_name,
            "objective_score": float(objective_score),
            "compressed_size": int(result.compressed_size),
            "compression_ratio": float(result.ratio),
            "bits_per_byte": float(result.bits_per_byte),
            "compression_time_ms": float(result.compression_time_ms),
            "decompression_time_ms": float(result.decompression_time_ms),
            "lossless": bool(result.lossless),
            "error": getattr(result, "error", None),
            "transformed_entropy": float(selector_summary["entropy"]),
            "metadata_size": int(selector_metadata_size),
            "is_runtime_selector_chain": True,
        }
        pair_rows.append(selector_pair_row)

        if selector_pair_row["lossless"] and selector_pair_row["error"] is None:
            selector_valid_model_count += 1

        pair_rank = _valid_pair_rank(selector_pair_row)
        if selector_best_pair_rank is None or pair_rank < selector_best_pair_rank:
            selector_best_pair_rank = pair_rank
            selector_best_pair_row = selector_pair_row

    if selector_best_pair_row is None:
        raise RuntimeError(f"No selector evaluation rows produced for chunk {chunk_id}")

    selector_chain_row: dict[str, Any] = {
        "chunk_id": chunk_id,
        "corpus_path": relative_path,
        "chunk_index": int(chunk_index),
        "chunk_offset": int(chunk_offset),
        "chunk_size": int(len(chunk)),
        "transform_chain_index": int(selector_chain_index),
        "transform_chain_name": selector_chain_name,
        "transform_actions": "identity"
        if not selector_transform_kind_names
        else "|".join(selector_transform_kind_names),
        "metadata_size": int(selector_metadata_size),
        "transformed_size": int(len(selector_transformed_bytes)),
        "transformed_entropy": float(selector_summary["entropy"]),
        "transformed_histogram_variance": float(selector_summary["histogram_variance"]),
        "transformed_run_density": float(selector_summary["run_density"]),
        "transformed_zero_density": float(selector_summary["zero_density"]),
        "transformed_text_ratio": float(selector_summary["text_ratio"]),
        "transformed_repetition_ratio": float(selector_summary["repetition_ratio"]),
        "best_model_index": int(selector_best_pair_row["model_index"]),
        "best_model_name": str(selector_best_pair_row["model_name"]),
        "best_objective_score": float(selector_best_pair_row["objective_score"]),
        "best_bits_per_byte": float(selector_best_pair_row["bits_per_byte"]),
        "best_ratio": float(selector_best_pair_row["compression_ratio"]),
        "best_compressed_size": int(selector_best_pair_row["compressed_size"]),
        "best_total_time_ms": float(
            selector_best_pair_row["compression_time_ms"]
            + selector_best_pair_row["decompression_time_ms"]
        ),
        "valid_model_count": int(selector_valid_model_count),
        "is_runtime_selector_chain": True,
    }
    selector_chain_row.update(_feature_mapping("transformed", selector_vector))
    chain_rows.append(selector_chain_row)

    chunk_row = _chunk_row_from_metrics(
        relative_path=relative_path,
        file_name=file_name,
        parent_dir=parent_dir,
        chunk_index=chunk_index,
        chunk_offset=chunk_offset,
        chunk_size=len(chunk),
        raw_summary=raw_summary,
        raw_vector=raw_vector,
        best_pair_row=best_pair_row,
        entropy_best_chain_row=entropy_best_chain_row,
        selector_chain_index=selector_chain_index,
        selector_chain_name=selector_chain_name,
        selector_vector=selector_vector,
        selector_best_pair_row=selector_best_pair_row,
        num_pairs=len(pair_rows),
        num_valid_pairs=sum(1 for row in pair_rows if row["lossless"] and row["error"] is None),
    )
    return chunk_row, chain_rows, pair_rows


def _evaluate_chunk_grid_star(
    args: tuple[tuple[str, str, str, int, int, bytes], str, str],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    task, domain, objective = args
    return _evaluate_chunk_grid(task, domain, objective)


def _parallel_evaluate_chunks(
    tasks: list[tuple[str, str, str, int, int, bytes]],
    domain: str,
    objective: str,
    workers: int | None,
    parallel_mode: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    if not tasks:
        return [], [], []

    worker_count = _default_workers(len(tasks)) if workers is None else max(1, workers)
    worker_count = min(worker_count, len(tasks))
    backend = _effective_parallel_mode(parallel_mode)
    eval_args = [(task, domain, objective) for task in tasks]
    chunk_rows: list[dict[str, Any]] = []
    chain_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []

    if worker_count <= 1:
        iterator = (
            _evaluate_chunk_grid(task, domain, objective)
            for task in tqdm(tasks, desc="Evaluating chunk grid", unit="chunk")
        )
    elif backend == "thread":
        executor = ThreadPoolExecutor(max_workers=worker_count)
        iterator = tqdm(
            executor.map(_evaluate_chunk_grid_star, eval_args),
            total=len(eval_args),
            desc="Evaluating chunk grid",
            unit="chunk",
        )
    else:
        executor = ProcessPoolExecutor(max_workers=worker_count)
        iterator = tqdm(
            executor.map(_evaluate_chunk_grid_star, eval_args),
            total=len(eval_args),
            desc="Evaluating chunk grid",
            unit="chunk",
        )

    try:
        for chunk_row, chunk_chain_rows, chunk_pair_rows in iterator:
            chunk_rows.append(chunk_row)
            chain_rows.extend(chunk_chain_rows)
            pair_rows.extend(chunk_pair_rows)
    finally:
        if worker_count > 1:
            executor.shutdown(wait=True)

    return chunk_rows, chain_rows, pair_rows


def _categoricalize(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    for column in columns:
        if column in df.columns:
            df[column] = df[column].astype("category")
    return df


def _save_dataframe(df: pd.DataFrame, csv_path: Path, parquet_path: Path) -> None:
    df.to_csv(csv_path, index=False)
    df.to_parquet(parquet_path, index=False)


def _safe_mutual_information(
    features: pd.DataFrame,
    labels: pd.Series,
) -> NDArray[np.float64]:
    if len(features) == 0 or labels.nunique(dropna=False) <= 1:
        return np.zeros(features.shape[1], dtype=np.float64)
    if labels.value_counts(dropna=False).min() <= 1:
        return np.zeros(features.shape[1], dtype=np.float64)
    try:
        return mutual_info_classif(
            features.to_numpy(),
            labels.to_numpy(),
            random_state=42,
            n_neighbors=max(1, min(3, len(features) - 1)),
        )
    except ValueError:
        return np.zeros(features.shape[1], dtype=np.float64)


def _build_feature_association_table(chunk_df: pd.DataFrame) -> pd.DataFrame:
    features = chunk_df[FEATURE_ASSOCIATION_COLUMNS].fillna(0.0)
    chain_labels = chunk_df["objective_best_chain_index"].astype(int)
    model_labels = chunk_df["objective_best_model_index"].astype(int)

    mi_chain = _safe_mutual_information(features, chain_labels)
    mi_model = _safe_mutual_information(features, model_labels)

    association_df = pd.DataFrame(
        {
            "feature": FEATURE_ASSOCIATION_COLUMNS,
            "mutual_info_to_best_chain": mi_chain,
            "mutual_info_to_best_model": mi_model,
        }
    )
    association_df["combined_signal"] = (
        association_df["mutual_info_to_best_chain"] + association_df["mutual_info_to_best_model"]
    )
    return association_df.sort_values(
        ["combined_signal", "mutual_info_to_best_chain", "mutual_info_to_best_model"],
        ascending=False,
        ignore_index=True,
    )


def _build_file_summary(chunk_df: pd.DataFrame) -> pd.DataFrame:
    grouped = chunk_df.groupby(["corpus_path", "file_name", "parent_dir"], observed=True)

    file_summary = grouped.agg(
        num_chunks=("chunk_id", "count"),
        mean_entropy=("raw_entropy", "mean"),
        mean_chunk_size=("chunk_size", "mean"),
        objective_gain_bits_per_byte=("objective_gain_vs_entropy_chain_bits_per_byte", "mean"),
    ).reset_index()

    dominant_chain = (
        chunk_df.groupby(["corpus_path", "objective_best_chain_name"], observed=True)
        .size()
        .to_frame("count")
        .reset_index()
        .sort_values(
            ["corpus_path", "count", "objective_best_chain_name"], ascending=[True, False, True]
        )
        .drop_duplicates("corpus_path")
        .rename(
            columns={
                "objective_best_chain_name": "dominant_best_chain",
                "count": "dominant_best_chain_count",
            }
        )
    )

    dominant_model = (
        chunk_df.groupby(["corpus_path", "objective_best_model_name"], observed=True)
        .size()
        .to_frame("count")
        .reset_index()
        .sort_values(
            ["corpus_path", "count", "objective_best_model_name"], ascending=[True, False, True]
        )
        .drop_duplicates("corpus_path")
        .rename(
            columns={
                "objective_best_model_name": "dominant_best_model",
                "count": "dominant_best_model_count",
            }
        )
    )

    merged = file_summary.merge(dominant_chain, on="corpus_path", how="left")
    merged = merged.merge(dominant_model, on="corpus_path", how="left")
    return merged.sort_values(["corpus_path"], ignore_index=True)


def _build_label_feature_profiles(chunk_df: pd.DataFrame, label_column: str) -> pd.DataFrame:
    grouped = chunk_df.groupby(label_column, observed=True)
    agg_map: dict[str, tuple[str, str]] = {"chunk_count": ("chunk_id", "count")}
    for column in PROFILE_FEATURE_COLUMNS:
        agg_map[f"mean_{column}"] = (column, "mean")
    profile_df = grouped.agg(**agg_map).reset_index()
    return profile_df.sort_values(
        ["chunk_count", label_column], ascending=[False, True], ignore_index=True
    )


def _save_preview_html(df: pd.DataFrame, path: Path, title: str) -> None:
    styled = (
        df.style.hide(axis="index")
        .set_caption(title)
        .background_gradient(cmap="YlGnBu", subset=df.select_dtypes(include=[np.number]).columns)
    )
    path.write_text(styled.to_html(), encoding="utf-8")


def _plot_label_distributions(chunk_df: pd.DataFrame, output_dir: Path) -> None:
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))

    model_counts = chunk_df["objective_best_model_name"].value_counts().sort_values(ascending=False)
    chain_counts = chunk_df["objective_best_chain_name"].value_counts().sort_values(ascending=False)

    sns.barplot(
        x=model_counts.values,
        y=model_counts.index,
        ax=axes[0],
        palette="crest",
        hue=model_counts.index,
        legend=False,
    )
    axes[0].set_title("Best Model Distribution")
    axes[0].set_xlabel("Chunks")
    axes[0].set_ylabel("Best model")

    sns.barplot(
        x=chain_counts.values,
        y=chain_counts.index,
        ax=axes[1],
        palette="flare",
        hue=chain_counts.index,
        legend=False,
    )
    axes[1].set_title("Best Transform-Chain Distribution")
    axes[1].set_xlabel("Chunks")
    axes[1].set_ylabel("Best chain")

    plt.tight_layout()
    plt.savefig(output_dir / "label_distributions.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_chain_model_heatmap(chunk_df: pd.DataFrame, output_dir: Path) -> None:
    heatmap_df = pd.crosstab(
        chunk_df["objective_best_chain_name"],
        chunk_df["objective_best_model_name"],
    )
    plt.figure(figsize=(14, 10))
    sns.heatmap(heatmap_df, annot=True, fmt="d", cmap="YlGnBu")
    plt.title("Best Chain vs Best Model")
    plt.xlabel("Best model")
    plt.ylabel("Best transform chain")
    plt.tight_layout()
    plt.savefig(output_dir / "chain_model_heatmap.png", dpi=160, bbox_inches="tight")
    plt.close()


def _plot_feature_associations(association_df: pd.DataFrame, output_dir: Path) -> None:
    top_chain = association_df.nlargest(12, "mutual_info_to_best_chain")
    top_model = association_df.nlargest(12, "mutual_info_to_best_model")

    fig, axes = plt.subplots(1, 2, figsize=(20, 8))

    sns.barplot(
        data=top_chain,
        x="mutual_info_to_best_chain",
        y="feature",
        ax=axes[0],
        palette="mako",
        hue="feature",
        legend=False,
    )
    axes[0].set_title("Top Features for Best Chain")
    axes[0].set_xlabel("Mutual information")
    axes[0].set_ylabel("Feature")

    sns.barplot(
        data=top_model,
        x="mutual_info_to_best_model",
        y="feature",
        ax=axes[1],
        palette="rocket",
        hue="feature",
        legend=False,
    )
    axes[1].set_title("Top Features for Best Model")
    axes[1].set_xlabel("Mutual information")
    axes[1].set_ylabel("Feature")

    plt.tight_layout()
    plt.savefig(output_dir / "feature_associations.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_alignment_analysis(chunk_df: pd.DataFrame, output_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    agreement_counts = (
        chunk_df["objective_chain_matches_entropy_chain"]
        .map({True: "Same chain", False: "Different chain"})
        .value_counts()
    )
    sns.barplot(
        x=agreement_counts.index,
        y=agreement_counts.values,
        ax=axes[0],
        palette="viridis",
        hue=agreement_counts.index,
        legend=False,
    )
    axes[0].set_title("Objective Label vs Entropy Label")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Chunks")

    sns.histplot(
        chunk_df["objective_gain_vs_entropy_chain_bits_per_byte"],
        bins=40,
        kde=True,
        ax=axes[1],
        color="#1f77b4",
    )
    axes[1].axvline(0.0, color="black", linestyle="--", linewidth=1.0)
    axes[1].set_title("Gain of Objective-Best Chain over Entropy-Best Chain")
    axes[1].set_xlabel("Bits/byte improvement")
    axes[1].set_ylabel("Chunks")

    plt.tight_layout()
    plt.savefig(output_dir / "entropy_alignment_analysis.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def _write_analysis_summary(
    chunk_df: pd.DataFrame,
    file_summary_df: pd.DataFrame,
    association_df: pd.DataFrame,
    chain_profile_df: pd.DataFrame,
    model_profile_df: pd.DataFrame,
    output_dir: Path,
    objective: str,
    domain: str,
    block_size: int,
) -> None:
    model_counts = chunk_df["objective_best_model_name"].value_counts().head(8)
    chain_counts = chunk_df["objective_best_chain_name"].value_counts().head(8)
    top_chain_features = association_df.nlargest(8, "mutual_info_to_best_chain")
    top_model_features = association_df.nlargest(8, "mutual_info_to_best_model")

    disagreement_rate = 1.0 - float(chunk_df["objective_chain_matches_entropy_chain"].mean())
    mean_gain = float(chunk_df["objective_gain_vs_entropy_chain_bits_per_byte"].mean())
    median_gain = float(chunk_df["objective_gain_vs_entropy_chain_bits_per_byte"].median())
    positive_gain_rate = float(
        (chunk_df["objective_gain_vs_entropy_chain_bits_per_byte"] > 0).mean()
    )
    top_chain_profile = chain_profile_df.head(5)
    top_model_profile = model_profile_df.head(5)

    lines = [
        "# Chunk Label Dataset Analysis",
        "",
        "## Run configuration",
        "",
        f"- Domain: `{domain}`",
        f"- Objective: `{objective}`",
        f"- Block size: `{block_size}` bytes",
        f"- Files analyzed: `{file_summary_df['corpus_path'].nunique()}`",
        f"- Chunks analyzed: `{len(chunk_df)}`",
        f"- Average chunk size: `{chunk_df['chunk_size'].mean():.1f}` bytes",
        "",
        "## Label quality vs entropy-only baseline",
        "",
        f"- Entropy/objective chain disagreement rate: `{disagreement_rate:.2%}`",
        f"- Mean bits/byte gain from objective-best chain: `{mean_gain:.4f}`",
        f"- Median bits/byte gain from objective-best chain: `{median_gain:.4f}`",
        f"- Chunks with positive gain over entropy-best chain: `{positive_gain_rate:.2%}`",
        "",
        "## Best model distribution",
        "",
    ]

    for model_name, count in model_counts.items():
        lines.append(f"- `{model_name}`: `{count}` chunks")

    lines.extend(["", "## Best transform-chain distribution", ""])
    for chain_name, count in chain_counts.items():
        lines.append(f"- `{chain_name}`: `{count}` chunks")

    lines.extend(["", "## Strongest feature signal for best chain", ""])
    for row in top_chain_features.to_dict(orient="records"):
        lines.append(
            f"- `{row['feature']}`: mutual information `{row['mutual_info_to_best_chain']:.4f}`"
        )

    lines.extend(["", "## Strongest feature signal for best model", ""])
    for row in top_model_features.to_dict(orient="records"):
        lines.append(
            f"- `{row['feature']}`: mutual information `{row['mutual_info_to_best_model']:.4f}`"
        )

    lines.extend(["", "## Feature Profiles By Best Chain", ""])
    for row in top_chain_profile.to_dict(orient="records"):
        lines.append(
            "- "
            f"`{row['objective_best_chain_name']}`: "
            f"chunks `{row['chunk_count']}`, "
            f"mean entropy `{row['mean_raw_entropy']:.4f}`, "
            f"mean run density `{row['mean_raw_run_density']:.4f}`, "
            f"mean zero density `{row['mean_raw_zero_density']:.4f}`, "
            f"mean text ratio `{row['mean_raw_text_ratio']:.4f}`"
        )

    lines.extend(["", "## Feature Profiles By Best Model", ""])
    for row in top_model_profile.to_dict(orient="records"):
        lines.append(
            "- "
            f"`{row['objective_best_model_name']}`: "
            f"chunks `{row['chunk_count']}`, "
            f"mean entropy `{row['mean_raw_entropy']:.4f}`, "
            f"mean run density `{row['mean_raw_run_density']:.4f}`, "
            f"mean zero density `{row['mean_raw_zero_density']:.4f}`, "
            f"mean text ratio `{row['mean_raw_text_ratio']:.4f}`"
        )

    lines.extend(["", "## Interpretation", ""])
    if disagreement_rate > 0.10:
        lines.append(
            "- The entropy-only transform label disagrees with the end-to-end best chain often enough that joint chain/model supervision is justified."
        )
    else:
        lines.append(
            "- The entropy-only transform label is often close to the end-to-end best chain, so joint supervision may help less than expected."
        )

    if (
        top_chain_features.iloc[0]["mutual_info_to_best_chain"] > 0.02
        or top_model_features.iloc[0]["mutual_info_to_best_model"] > 0.02
    ):
        lines.append(
            "- The feature-label associations are non-trivial, which supports moving ahead with supervised MLP/XGBoost training on this dataset."
        )
    else:
        lines.append(
            "- The feature-label signal is weak on this corpus, so the next step should probably revisit the feature set before retraining selectors."
        )

    (output_dir / "analysis_summary.md").write_text("\n".join(lines), encoding="utf-8")


def _run_analysis(
    chunk_df: pd.DataFrame,
    chain_df: pd.DataFrame,
    pair_df: pd.DataFrame,
    output_dir: Path,
    objective: str,
    domain: str,
    block_size: int,
) -> dict[str, Path]:
    file_summary_df = _build_file_summary(chunk_df)
    association_df = _build_feature_association_table(chunk_df)
    chain_profile_df = _build_label_feature_profiles(chunk_df, "objective_best_chain_name")
    model_profile_df = _build_label_feature_profiles(chunk_df, "objective_best_model_name")

    file_summary_csv = output_dir / "file_summary.csv"
    file_summary_parquet = output_dir / "file_summary.parquet"
    _save_dataframe(file_summary_df, file_summary_csv, file_summary_parquet)

    association_csv = output_dir / "feature_associations.csv"
    association_parquet = output_dir / "feature_associations.parquet"
    _save_dataframe(association_df, association_csv, association_parquet)

    chain_profile_csv = output_dir / "best_chain_feature_profiles.csv"
    chain_profile_parquet = output_dir / "best_chain_feature_profiles.parquet"
    _save_dataframe(chain_profile_df, chain_profile_csv, chain_profile_parquet)

    model_profile_csv = output_dir / "best_model_feature_profiles.csv"
    model_profile_parquet = output_dir / "best_model_feature_profiles.parquet"
    _save_dataframe(model_profile_df, model_profile_csv, model_profile_parquet)

    preview_columns = [
        "chunk_id",
        "corpus_path",
        "chunk_index",
        "chunk_size",
        "raw_block_type",
        "raw_entropy",
        "objective_best_chain_name",
        "objective_best_model_name",
        "objective_best_bits_per_byte",
        "entropy_best_chain_name",
        "objective_gain_vs_entropy_chain_bits_per_byte",
    ]
    chunk_preview = chunk_df.sort_values(["corpus_path", "chunk_index"])[preview_columns].head(500)
    file_preview = file_summary_df.head(500)
    association_preview = association_df.head(200)
    chain_profile_preview = chain_profile_df.head(50)
    model_profile_preview = model_profile_df.head(50)
    _save_preview_html(
        chunk_preview, output_dir / "chunk_labels_preview.html", "Chunk label preview"
    )
    _save_preview_html(
        file_preview, output_dir / "file_summary_preview.html", "File summary preview"
    )
    _save_preview_html(
        association_preview,
        output_dir / "feature_associations_preview.html",
        "Feature association preview",
    )
    _save_preview_html(
        chain_profile_preview,
        output_dir / "best_chain_feature_profiles_preview.html",
        "Best chain feature profiles",
    )
    _save_preview_html(
        model_profile_preview,
        output_dir / "best_model_feature_profiles_preview.html",
        "Best model feature profiles",
    )

    _plot_label_distributions(chunk_df, output_dir)
    _plot_chain_model_heatmap(chunk_df, output_dir)
    _plot_feature_associations(association_df, output_dir)
    _plot_alignment_analysis(chunk_df, output_dir)
    _write_analysis_summary(
        chunk_df=chunk_df,
        file_summary_df=file_summary_df,
        association_df=association_df,
        chain_profile_df=chain_profile_df,
        model_profile_df=model_profile_df,
        output_dir=output_dir,
        objective=objective,
        domain=domain,
        block_size=block_size,
    )

    manifest = {
        "chunk_labels_csv": output_dir / "chunk_labels.csv",
        "chunk_labels_parquet": output_dir / "chunk_labels.parquet",
        "chunk_chain_metrics_csv": output_dir / "chunk_chain_metrics.csv",
        "chunk_chain_metrics_parquet": output_dir / "chunk_chain_metrics.parquet",
        "chunk_model_metrics_csv": output_dir / "chunk_model_metrics.csv.gz",
        "chunk_model_metrics_parquet": output_dir / "chunk_model_metrics.parquet",
        "file_summary_csv": file_summary_csv,
        "feature_associations_csv": association_csv,
        "best_chain_feature_profiles_csv": chain_profile_csv,
        "best_model_feature_profiles_csv": model_profile_csv,
        "analysis_summary": output_dir / "analysis_summary.md",
        "label_distributions_plot": output_dir / "label_distributions.png",
        "chain_model_heatmap_plot": output_dir / "chain_model_heatmap.png",
        "feature_associations_plot": output_dir / "feature_associations.png",
        "entropy_alignment_plot": output_dir / "entropy_alignment_analysis.png",
    }
    return manifest


def build_chunk_label_dataset(
    corpus_dir: Path,
    output_dir: Path,
    domain: str = "text",
    block_size: int = 65_536,
    min_chunk_size: int = 1_024,
    max_docs: int | None = None,
    max_chunks: int | None = None,
    objective: str = "balanced",
    workers: int | None = None,
    parallel_mode: str = "auto",
) -> dict[str, Path]:
    if not RUST_BINDINGS_AVAILABLE:
        raise ImportError("tai_p1_py is required. Install it with maturin develop.")

    normalized_domain = _normalize_domain(domain)
    normalized_objective = _normalize_objective(objective)
    corpus_dir = corpus_dir.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    tasks = _build_chunk_tasks(
        corpus_dir=corpus_dir,
        domain=normalized_domain,
        block_size=block_size,
        min_chunk_size=min_chunk_size,
        max_docs=max_docs,
        max_chunks=max_chunks,
    )
    if not tasks:
        raise ValueError(f"No chunk tasks available under {corpus_dir}")

    chunk_rows, chain_rows, pair_rows = _parallel_evaluate_chunks(
        tasks=tasks,
        domain=normalized_domain,
        objective=normalized_objective,
        workers=workers,
        parallel_mode=parallel_mode,
    )

    chunk_df = pd.DataFrame.from_records(chunk_rows).sort_values(
        ["corpus_path", "chunk_index"], ignore_index=True
    )
    chain_df = pd.DataFrame.from_records(chain_rows).sort_values(
        ["corpus_path", "chunk_index", "transform_chain_index"],
        ignore_index=True,
    )
    pair_df = pd.DataFrame.from_records(pair_rows).sort_values(
        ["corpus_path", "chunk_index", "transform_chain_index", "model_index"],
        ignore_index=True,
    )

    chunk_df = _categoricalize(
        chunk_df,
        [
            "corpus_path",
            "file_name",
            "parent_dir",
            "raw_block_type",
            "objective_best_chain_name",
            "objective_best_model_name",
            "entropy_best_chain_name",
            "entropy_chain_best_model_name",
            "selector_chain_name",
            "selector_best_model_name",
        ],
    )
    chain_df = _categoricalize(
        chain_df,
        [
            "corpus_path",
            "transform_chain_name",
            "transform_actions",
            "best_model_name",
        ],
    )
    pair_df = _categoricalize(
        pair_df,
        [
            "corpus_path",
            "transform_chain_name",
            "transform_actions",
            "model_name",
            "error",
        ],
    )

    _save_dataframe(
        chunk_df,
        output_dir / "chunk_labels.csv",
        output_dir / "chunk_labels.parquet",
    )
    _save_dataframe(
        chain_df,
        output_dir / "chunk_chain_metrics.csv",
        output_dir / "chunk_chain_metrics.parquet",
    )
    pair_df.to_csv(output_dir / "chunk_model_metrics.csv.gz", index=False, compression="gzip")
    pair_df.to_parquet(output_dir / "chunk_model_metrics.parquet", index=False)

    manifest = _run_analysis(
        chunk_df=chunk_df,
        chain_df=chain_df,
        pair_df=pair_df,
        output_dir=output_dir,
        objective=normalized_objective,
        domain=normalized_domain,
        block_size=block_size,
    )

    run_metadata = {
        "corpus_dir": str(corpus_dir),
        "output_dir": str(output_dir),
        "domain": normalized_domain,
        "objective": normalized_objective,
        "sample_representation": (
            "decoded_image_native_raw" if normalized_domain == "image" else "fixed_file_blocks"
        ),
        "block_size": int(block_size),
        "min_chunk_size": int(min_chunk_size),
        "max_docs": max_docs,
        "max_chunks": max_chunks,
        "workers": workers,
        "parallel_mode": parallel_mode,
        "num_chunks": int(len(chunk_df)),
        "num_chain_rows": int(len(chain_df)),
        "num_pair_rows": int(len(pair_df)),
        "artifacts": {key: str(value) for key, value in manifest.items()},
    }
    metadata_path = output_dir / "chunk_label_run_metadata.json"
    metadata_path.write_text(json.dumps(run_metadata, indent=2), encoding="utf-8")
    manifest["run_metadata"] = metadata_path
    return manifest
