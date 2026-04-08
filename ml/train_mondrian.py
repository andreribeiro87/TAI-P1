from __future__ import annotations

from pathlib import Path

import numpy as np
from tqdm import tqdm

from ml.export_weights import export_mondrian_bootstrap
from ml.features import FeatureVectorBuilder
from ml.mondrian_forest import MondrianForest, RegimeType, classify_regime
from ml.sampler import SKIP_TRAINING_ARTIFACT_SUFFIXES, corpus_file_is_candidate

try:
    import wandb

    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False


def _candidate_files(corpus_dir: Path, max_docs: int | None) -> list[Path]:
    files = [
        path
        for path in sorted(corpus_dir.rglob("*"))
        if corpus_file_is_candidate(path, SKIP_TRAINING_ARTIFACT_SUFFIXES)
    ]
    if max_docs is not None:
        return files[:max_docs]
    return files


def _window_entropy(builder: FeatureVectorBuilder) -> float:
    if not builder.window:
        return 0.0

    total = float(len(builder.window))
    probs = builder.histogram[builder.histogram > 0] / total
    if probs.size == 0:
        return 0.0
    return float(-np.sum(probs * np.log2(probs)))


def _window_text_ratio(window: list[int]) -> float:
    if not window:
        return 0.0
    text_bytes = sum(1 for byte in window if 32 <= byte < 127 or byte in (9, 10, 13))
    return text_bytes / len(window)


def _window_run_density(window: list[int]) -> float:
    if not window:
        return 0.0

    run_bytes = 0
    start = 0
    while start < len(window):
        byte = window[start]
        end = start + 1
        while end < len(window) and window[end] == byte:
            end += 1
        if end - start >= 4:
            run_bytes += end - start
        start = end
    return run_bytes / len(window)


def _window_unique_ratio(window: list[int]) -> float:
    if not window:
        return 0.0
    return len(set(window)) / 256.0


def _current_regime_label(builder: FeatureVectorBuilder) -> int:
    if not builder.window:
        return RegimeType.BINARY.value

    entropy = _window_entropy(builder)
    text_ratio = _window_text_ratio(builder.window)
    run_density = _window_run_density(builder.window)
    unique_ratio = _window_unique_ratio(builder.window)
    return classify_regime(entropy, text_ratio, run_density, unique_ratio).value


def train(
    corpus_dir: Path,
    output_dir: Path = Path("ml/weights/mondrian"),
    n_trees: int = 10,
    discount_param: float = 10.0,
    max_depth: int = 20,
    drift_threshold: float = 0.15,
    ema_alpha: float = 0.01,
    min_samples_before_drift: int = 100,
    sample_stride: int = 32,
    max_docs: int | None = None,
    max_samples: int | None = 200_000,
    seed: int = 0,
    wandb_project: str | None = None,
    wandb_run_name: str | None = None,
) -> dict[str, Path]:
    if sample_stride <= 0:
        raise ValueError("sample_stride must be positive")
    if n_trees <= 0:
        raise ValueError("n_trees must be positive")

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
                "trainer": "mondrian-bootstrap",
                "corpus_dir": str(corpus_dir),
                "n_trees": n_trees,
                "discount_param": discount_param,
                "max_depth": max_depth,
                "drift_threshold": drift_threshold,
                "ema_alpha": ema_alpha,
                "min_samples_before_drift": min_samples_before_drift,
                "sample_stride": sample_stride,
                "max_docs": max_docs,
                "max_samples": max_samples,
                "seed": seed,
            },
        )

    np.random.seed(seed)
    forest = MondrianForest(
        n_trees=n_trees,
        n_classes=4,
        feature_dim=41,
        discount_param=discount_param,
        max_depth=max_depth,
        drift_threshold=drift_threshold,
        ema_alpha=ema_alpha,
        min_samples_before_drift=min_samples_before_drift,
    )

    processed_files = 0
    processed_bytes = 0
    sampled_examples = 0

    for path in tqdm(files, desc="Training Mondrian bootstrap", unit="file"):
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
                label = _current_regime_label(builder)
                forest.update(feature, label)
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

    artifact_metadata = {
        "trainer": "mondrian-bootstrap",
        "corpus_dir": str(corpus_dir),
        "processed_files": processed_files,
        "processed_bytes": processed_bytes,
        "sampled_examples": sampled_examples,
        "sample_stride": sample_stride,
        "max_docs": max_docs,
        "max_samples": max_samples,
        "seed": seed,
    }
    artifacts = export_mondrian_bootstrap(
        forest,
        output_dir,
        artifact_name="mondrian_bootstrap",
        rng_seed=seed,
        metadata=artifact_metadata,
    )

    if run is not None:
        run.log(
            {
                "processed_files": processed_files,
                "processed_bytes": processed_bytes,
                "sampled_examples": sampled_examples,
                "forest_total_samples": forest.total_samples,
                "error_ema": forest.error_ema,
            }
        )
        run.summary["binary_path"] = str(artifacts["binary"])
        run.summary["metadata_path"] = str(artifacts["metadata"])
        run.finish()

    return artifacts
