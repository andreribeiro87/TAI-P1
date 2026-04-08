from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from tqdm import tqdm

from ml.export_weights import export_knn_bootstrap
from ml.features import FeatureVectorBuilder
from ml.knn import KNNBytePredictor
from ml.sampler import SKIP_TRAINING_ARTIFACT_SUFFIXES, corpus_file_is_candidate

try:
    import wandb

    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

if TYPE_CHECKING:
    from numpy.typing import NDArray


def _candidate_files(corpus_dir: Path, max_docs: int | None) -> list[Path]:
    files = [
        path
        for path in sorted(corpus_dir.rglob("*"))
        if corpus_file_is_candidate(path, SKIP_TRAINING_ARTIFACT_SUFFIXES)
    ]
    if max_docs is not None:
        return files[:max_docs]
    return files


def _update_reservoir(
    reservoir: list[tuple[int, NDArray[np.float32], int]],
    sample_index: int,
    feature: NDArray[np.float32],
    label: int,
    capacity: int,
    rng: np.random.Generator,
) -> None:
    item = (sample_index, feature.copy(), label)
    if len(reservoir) < capacity:
        reservoir.append(item)
        return

    replace_at = int(rng.integers(0, sample_index + 1))
    if replace_at < capacity:
        reservoir[replace_at] = item


def train(
    corpus_dir: Path,
    output_dir: Path = Path("ml/weights/knn"),
    window_size: int = 4096,
    k: int = 16,
    adaptive_k: bool = True,
    min_k: int = 4,
    max_k: int = 32,
    sample_stride: int = 32,
    max_docs: int | None = None,
    max_samples: int | None = 200_000,
    seed: int = 0,
    wandb_project: str | None = None,
    wandb_run_name: str | None = None,
) -> dict[str, Path]:
    if sample_stride <= 0:
        raise ValueError("sample_stride must be positive")
    if window_size <= 0:
        raise ValueError("window_size must be positive")

    files = _candidate_files(corpus_dir, max_docs)
    if not files:
        raise ValueError(f"No corpus files found under {corpus_dir}")

    run = None
    if wandb_project:
        if not WANDB_AVAILABLE:
            raise RuntimeError("wandb is not installed in the active environment")
        run = wandb.init(
            project=wandb_project,
            name=wandb_run_name,
            config={
                "trainer": "knn-bootstrap",
                "corpus_dir": str(corpus_dir),
                "window_size": window_size,
                "k": k,
                "adaptive_k": adaptive_k,
                "min_k": min_k,
                "max_k": max_k,
                "sample_stride": sample_stride,
                "max_docs": max_docs,
                "max_samples": max_samples,
                "seed": seed,
            },
        )

    rng = np.random.default_rng(seed)
    reservoir: list[tuple[int, NDArray[np.float32], int]] = []
    sampled_examples = 0
    processed_files = 0
    processed_bytes = 0

    for path in tqdm(files, desc="Training KNN bootstrap", unit="file"):
        try:
            data = path.read_bytes()
        except OSError:
            continue

        builder = FeatureVectorBuilder()
        recent_bytes: list[int] = []

        for position, byte in enumerate(data):
            if position % sample_stride == 0:
                feature = builder.build(
                    list(reversed(recent_bytes)),
                    None,
                    position,
                    (0, False, 0),
                    0,
                )
                _update_reservoir(
                    reservoir,
                    sampled_examples,
                    feature,
                    byte,
                    window_size,
                    rng,
                )
                sampled_examples += 1
                if max_samples is not None and sampled_examples >= max_samples:
                    break

            builder.update(byte)
            recent_bytes.append(byte)
            if len(recent_bytes) > 8:
                recent_bytes.pop(0)

        processed_files += 1
        processed_bytes += len(data)
        if max_samples is not None and sampled_examples >= max_samples:
            break

    reservoir.sort(key=lambda item: item[0])

    predictor = KNNBytePredictor(
        window_size=window_size,
        k=k,
        feature_dim=41,
        adaptive_k=adaptive_k,
        min_k=min_k,
        max_k=max_k,
    )
    for _, feature, label in reservoir:
        predictor.update(feature, label)

    artifact_metadata = {
        "trainer": "knn-bootstrap",
        "corpus_dir": str(corpus_dir),
        "processed_files": processed_files,
        "processed_bytes": processed_bytes,
        "sampled_examples": sampled_examples,
        "sample_stride": sample_stride,
        "max_docs": max_docs,
        "max_samples": max_samples,
        "seed": seed,
    }
    artifacts = export_knn_bootstrap(
        predictor,
        output_dir,
        artifact_name="knn_bootstrap",
        metadata=artifact_metadata,
    )

    if run is not None:
        run.log(
            {
                "processed_files": processed_files,
                "processed_bytes": processed_bytes,
                "sampled_examples": sampled_examples,
                "bootstrap_points": len(predictor.byte_labels),
            }
        )
        run.summary["binary_path"] = str(artifacts["binary"])
        run.summary["metadata_path"] = str(artifacts["metadata"])
        run.finish()

    return artifacts
