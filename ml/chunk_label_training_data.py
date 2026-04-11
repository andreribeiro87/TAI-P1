"""Load chunk-label supervision artifacts for downstream training.

This module provides dataset-backed loaders for the reorder MLP and the
empirical XGBoost selector so they can train from the saved chunk-label
artifacts instead of recomputing labels from the raw corpus.
"""

from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

try:
    import pyarrow.parquet as pq

    PARQUET_AVAILABLE = True
except ImportError:
    pq = None
    PARQUET_AVAILABLE = False

if TYPE_CHECKING:
    from numpy.typing import NDArray


EMPIRICAL_MODEL_NAMES: list[str] = [
    "order0",
    "order0_adaptive",
    "order1",
    "order2",
    "order3",
    "ppm_lite",
    "ppm_z",
    "fenwick_order0",
    "fenwick_order1",
    "fenwick_order2",
    "ppm_d",
    "ppm_star",
    "lz77",
    "lz78",
    "cmix",
    "fxcmix",
    "glibc_rand_byte",
]


def _sample_indices(num_rows: int, max_rows: int | None) -> NDArray[np.int64]:
    if max_rows is None or num_rows <= max_rows:
        return np.arange(num_rows, dtype=np.int64)

    rng = np.random.default_rng(42)
    return np.sort(rng.choice(num_rows, size=max_rows, replace=False).astype(np.int64))


def _load_run_metadata(dataset_dir: Path) -> dict[str, Any]:
    metadata_path = dataset_dir / "chunk_label_run_metadata.json"
    if not metadata_path.exists():
        return {}

    return json.loads(metadata_path.read_text(encoding="utf-8"))


def _read_table_column_names(dataset_dir: Path, stem: str) -> list[str]:
    parquet_path = dataset_dir / f"{stem}.parquet"
    if parquet_path.exists() and PARQUET_AVAILABLE:
        return list(pq.read_schema(parquet_path).names)

    csv_path = dataset_dir / f"{stem}.csv"
    gzip_path = dataset_dir / f"{stem}.csv.gz"
    source_path = csv_path if csv_path.exists() else gzip_path
    if not source_path.exists():
        raise FileNotFoundError(f"Missing dataset artifact for {stem} in {dataset_dir}")

    opener = gzip.open if source_path.suffix == ".gz" else open
    with opener(source_path, "rt", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
    if header is None:
        raise ValueError(f"{source_path} is empty")
    return list(header)


def _read_table_rows(dataset_dir: Path, stem: str) -> list[dict[str, str]]:
    csv_path = dataset_dir / f"{stem}.csv"
    gzip_path = dataset_dir / f"{stem}.csv.gz"
    source_path = csv_path if csv_path.exists() else gzip_path
    if not source_path.exists():
        raise FileNotFoundError(f"Missing dataset artifact for {stem} in {dataset_dir}")

    opener = gzip.open if source_path.suffix == ".gz" else open
    with opener(source_path, "rt", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _column_to_numpy(table: Any, column_name: str, dtype: Any) -> NDArray[Any]:
    array = table.column(column_name).combine_chunks()
    return np.asarray(array.to_numpy(zero_copy_only=False), dtype=dtype)


def _column_to_list(table: Any, column_name: str) -> list[Any]:
    array = table.column(column_name).combine_chunks()
    return list(array.to_pylist())


def _read_chunk_label_columns(
    dataset_dir: Path,
    columns: list[str],
) -> dict[str, NDArray[Any] | list[Any]]:
    parquet_path = dataset_dir / "chunk_labels.parquet"
    if parquet_path.exists() and PARQUET_AVAILABLE:
        table = pq.read_table(parquet_path, columns=columns)
        out: dict[str, NDArray[Any] | list[Any]] = {}
        for column in columns:
            if column == "chunk_id" or column.endswith("_name"):
                out[column] = _column_to_list(table, column)
            else:
                dtype = np.int64 if column.endswith("_index") else np.float32
                out[column] = _column_to_numpy(table, column, dtype)
        return out

    rows = _read_table_rows(dataset_dir, "chunk_labels")
    out = {column: [] for column in columns}
    for row in rows:
        for column in columns:
            out[column].append(row[column])

    converted: dict[str, NDArray[Any] | list[Any]] = {}
    for column, values in out.items():
        if column == "chunk_id" or column.endswith("_name"):
            converted[column] = list(values)
        elif column.endswith("_index"):
            converted[column] = np.asarray(values, dtype=np.int64)
        else:
            converted[column] = np.asarray(values, dtype=np.float32)
    return converted


def _feature_columns(column_names: list[str], prefix: str) -> list[str]:
    return [name for name in column_names if name.startswith(prefix)]


def _validate_feature_count(columns: list[str], expected_dim: int | None = None) -> None:
    if expected_dim is not None and len(columns) != expected_dim:
        raise ValueError(
            f"Expected {expected_dim} feature columns, found {len(columns)}: {columns}"
        )
    if len(columns) == 0:
        raise ValueError("No feature columns found")


def load_reorder_chunk_label_dataset(
    dataset_dir: Path,
    max_chunks: int | None = None,
    expected_domain: str | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.int64], dict[str, Any]]:
    dataset_dir = dataset_dir.resolve()
    metadata = _load_run_metadata(dataset_dir)
    dataset_domain = metadata.get("domain")
    if (
        expected_domain is not None
        and dataset_domain is not None
        and dataset_domain != expected_domain
    ):
        raise ValueError(
            f"Chunk-label dataset domain is {dataset_domain!r}, expected {expected_domain!r}"
        )

    column_names = _read_table_column_names(dataset_dir, "chunk_labels")
    raw_feature_columns = _feature_columns(column_names, "raw_mlp_")
    _validate_feature_count(raw_feature_columns)

    columns = ["chunk_id", "objective_best_chain_index", *raw_feature_columns]
    loaded = _read_chunk_label_columns(dataset_dir, columns)
    indices = _sample_indices(len(loaded["chunk_id"]), max_chunks)

    features = np.stack(
        [np.asarray(loaded[column], dtype=np.float32)[indices] for column in raw_feature_columns],
        axis=1,
    ).astype(np.float32)
    labels = np.asarray(loaded["objective_best_chain_index"], dtype=np.int64)[indices]

    info = {
        "dataset_dir": str(dataset_dir),
        "metadata": metadata,
        "feature_columns": raw_feature_columns,
        "num_rows": int(len(labels)),
    }
    return features, labels, info


def load_xgboost_chunk_label_dataset(
    dataset_dir: Path,
    transform_mode: str,
    max_chunks: int | None = None,
) -> tuple[
    NDArray[np.float32],
    NDArray[np.float32],
    dict[str, int],
    dict[str, int],
    dict[str, Any],
]:
    dataset_dir = dataset_dir.resolve()
    metadata = _load_run_metadata(dataset_dir)

    chunk_column_names = _read_table_column_names(dataset_dir, "chunk_labels")
    raw_feature_columns = _feature_columns(chunk_column_names, "raw_mlp_")
    _validate_feature_count(raw_feature_columns)

    selected_columns = [
        "chunk_id",
        "objective_best_chain_index",
        "objective_best_chain_name",
        *raw_feature_columns,
    ]
    chunk_loaded = _read_chunk_label_columns(dataset_dir, selected_columns)
    selection = _sample_indices(len(chunk_loaded["chunk_id"]), max_chunks)

    chunk_ids = [str(chunk_loaded["chunk_id"][int(index)]) for index in selection]
    objective_chain_indices = np.asarray(
        chunk_loaded["objective_best_chain_index"], dtype=np.int64
    )[selection]
    objective_chain_names = [
        str(chunk_loaded["objective_best_chain_name"][int(index)]) for index in selection
    ]
    chunk_index_by_id = {chunk_id: idx for idx, chunk_id in enumerate(chunk_ids)}

    candidate_names = EMPIRICAL_MODEL_NAMES
    failure_penalty = np.float32(1e6)
    costs = np.full((len(chunk_ids), len(candidate_names)), failure_penalty, dtype=np.float32)

    if transform_mode == "raw":
        feature_matrix = np.stack(
            [
                np.asarray(chunk_loaded[column], dtype=np.float32)[selection]
                for column in raw_feature_columns
            ],
            axis=1,
        ).astype(np.float32)
        selected_chain_indices = np.zeros(len(chunk_ids), dtype=np.int64)
        transform_histogram = {"identity": len(chunk_ids)}
    else:
        chain_column_names = _read_table_column_names(dataset_dir, "chunk_chain_metrics")
        transformed_feature_columns = _feature_columns(chain_column_names, "transformed_mlp_")
        _validate_feature_count(transformed_feature_columns)

        feature_matrix = np.zeros(
            (len(chunk_ids), len(transformed_feature_columns)), dtype=np.float32
        )
        found_features = np.zeros(len(chunk_ids), dtype=bool)
        selected_chain_indices = objective_chain_indices.copy()
        transform_histogram: dict[str, int] = {}
        for chain_name in objective_chain_names:
            transform_histogram[chain_name] = transform_histogram.get(chain_name, 0) + 1

        chain_parquet_path = dataset_dir / "chunk_chain_metrics.parquet"
        if chain_parquet_path.exists() and PARQUET_AVAILABLE:
            table = pq.read_table(
                chain_parquet_path,
                columns=["chunk_id", "transform_chain_index", *transformed_feature_columns],
            )
            table_chunk_ids = _column_to_list(table, "chunk_id")
            table_chain_indices = _column_to_numpy(table, "transform_chain_index", np.int64)
            feature_arrays = [
                _column_to_numpy(table, column, np.float32)
                for column in transformed_feature_columns
            ]
            for row_index, chunk_id in enumerate(table_chunk_ids):
                chunk_index = chunk_index_by_id.get(str(chunk_id))
                if chunk_index is None:
                    continue
                if int(table_chain_indices[row_index]) != int(selected_chain_indices[chunk_index]):
                    continue
                feature_matrix[chunk_index] = [feature[row_index] for feature in feature_arrays]
                found_features[chunk_index] = True
        else:
            for row in _read_table_rows(dataset_dir, "chunk_chain_metrics"):
                chunk_index = chunk_index_by_id.get(str(row["chunk_id"]))
                if chunk_index is None:
                    continue
                if int(row["transform_chain_index"]) != int(selected_chain_indices[chunk_index]):
                    continue
                feature_matrix[chunk_index] = np.asarray(
                    [row[column] for column in transformed_feature_columns],
                    dtype=np.float32,
                )
                found_features[chunk_index] = True

        missing_feature_count = int((~found_features).sum())
        if missing_feature_count:
            raise ValueError(
                f"Missing transformed feature rows for {missing_feature_count} selected chunk(s) in {dataset_dir}"
            )

    pair_parquet_path = dataset_dir / "chunk_model_metrics.parquet"
    if pair_parquet_path.exists() and PARQUET_AVAILABLE:
        table = pq.read_table(
            pair_parquet_path,
            columns=["chunk_id", "transform_chain_index", "model_index", "objective_score"],
        )
        pair_chunk_ids = _column_to_list(table, "chunk_id")
        pair_chain_indices = _column_to_numpy(table, "transform_chain_index", np.int64)
        pair_model_indices = _column_to_numpy(table, "model_index", np.int64)
        pair_scores = _column_to_numpy(table, "objective_score", np.float32)

        for row_index, chunk_id in enumerate(pair_chunk_ids):
            chunk_index = chunk_index_by_id.get(str(chunk_id))
            if chunk_index is None:
                continue
            if int(pair_chain_indices[row_index]) != int(selected_chain_indices[chunk_index]):
                continue
            model_index = int(pair_model_indices[row_index])
            costs[chunk_index, model_index] = pair_scores[row_index]
    else:
        for row in _read_table_rows(dataset_dir, "chunk_model_metrics"):
            chunk_index = chunk_index_by_id.get(str(row["chunk_id"]))
            if chunk_index is None:
                continue
            if int(row["transform_chain_index"]) != int(selected_chain_indices[chunk_index]):
                continue
            model_index = int(row["model_index"])
            costs[chunk_index, model_index] = np.float32(row["objective_score"])

    winners = np.argmin(costs, axis=1)
    winner_histogram = {
        candidate_names[index]: int(np.sum(winners == index))
        for index in range(len(candidate_names))
    }

    info = {
        "dataset_dir": str(dataset_dir),
        "metadata": metadata,
        "num_rows": int(len(chunk_ids)),
        "transform_mode": transform_mode,
    }
    return feature_matrix, costs, winner_histogram, transform_histogram, info
