"""Train an XGBoost multiclass classifier for transform-chain selection.

Replaces the MLP-based learned reorder with a gradient-boosted tree model,
which is better suited for this small-to-medium tabular classification task
(~5K samples, 38–48 features, 13 classes).

Reference:
  Grinsztajn et al., "Why do tree-based models still outperform deep learning
  on tabular data?" NeurIPS 2022 (arXiv:2207.08815)

Usage:
    # From pre-computed chunk labels (fast):
    uv run nexus-ml train-reorder-xgb \\
      --chunk-labels-dir eda_output/chunk_labels_text_full_ratio \\
      --output-dir ml/weights \\
      --domain text

    # From raw corpus (recomputes features with 48-dim extended vector):
    uv run nexus-ml train-reorder-xgb \\
      --corpus-dir train-data \\
      --output-dir ml/weights \\
      --domain text \\
      --extended-features
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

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

    XGBOOST_AVAILABLE = True
except ImportError:
    xgb = None
    XGBOOST_AVAILABLE = False

from ml.chunk_label_training_data import load_reorder_chunk_label_dataset
from ml.features import (
    REORDER_INPUT_DIM,
    XGB_REORDER_INPUT_DIM,
    extract_reorder_feature_vector,
    extract_xgb_reorder_features,
)
from ml.sampler import (
    SKIP_TRAINING_ARTIFACT_SUFFIXES,
    CorpusEpochSampler,
    DocumentScope,
    corpus_file_is_candidate,
)
from ml.train_learned_reorder import (
    _normalize_domain,
    _resolve_domain_corpus_dir,
    chain_names_for_domain,
    chain_recipes_for_domain,
    load_chunks_from_paths,
    optimal_chain_for_block_empirical,
    resolve_training_device,
    split_train_val_indices,
)

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable


def _gil_enabled() -> bool:
    fn = getattr(sys, "_is_gil_enabled", None)
    if fn is None:
        return True
    return bool(fn())


def _default_workers(num_tasks: int) -> int:
    cpu = os.cpu_count() or 4
    return max(1, min(64, cpu, max(1, num_tasks)))


def _build_dataset_from_corpus(
    corpus_dir: Path,
    domain: str,
    block_size: int,
    max_docs: int | None,
    max_chunks: int | None,
    io_workers: int | None,
    parallel_workers: int | None,
    extended_features: bool,
) -> tuple[np.ndarray, np.ndarray]:
    from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

    corpus_dir = _resolve_domain_corpus_dir(corpus_dir, domain)
    sampler = CorpusEpochSampler(
        corpus_root=corpus_dir,
        min_per_type=1,
        sample_size=None,
        seed=42,
        scope=DocumentScope.TOP_LEVEL,
        skip_suffixes=SKIP_TRAINING_ARTIFACT_SUFFIXES,
    )
    sampler.index()
    paths = sampler.sample_epoch(0)
    if max_docs is not None and len(paths) > max_docs:
        paths = paths[:max_docs]

    chunks = load_chunks_from_paths(
        paths,
        block_size=block_size,
        io_workers=io_workers,
        desc="Loading corpus chunks",
    )
    if max_chunks is not None and len(chunks) > max_chunks:
        rng = np.random.RandomState(42)
        indices = rng.permutation(len(chunks))[:max_chunks]
        chunks = [chunks[i] for i in indices]

    print(f"  Loaded {len(chunks)} chunks from corpus")

    feature_fn = extract_xgb_reorder_features if extended_features else extract_reorder_feature_vector

    def _process_chunk(chunk: bytes) -> tuple[np.ndarray, int]:
        feat = np.asarray(feature_fn(chunk), dtype=np.float32)
        label = optimal_chain_for_block_empirical(chunk, domain)
        return feat, label

    nw = parallel_workers if parallel_workers is not None else _default_workers(len(chunks))
    nw = max(1, min(nw, len(chunks)))

    backend = "thread" if not _gil_enabled() else "process"
    Executor = ThreadPoolExecutor if backend == "thread" else ProcessPoolExecutor

    if nw <= 1:
        results = [_process_chunk(c) for c in tqdm(chunks, desc="Computing labels")]
    else:
        chunksize = max(1, len(chunks) // (nw * 8))
        with Executor(max_workers=nw) as ex:
            results = list(tqdm(
                ex.map(_process_chunk, chunks, chunksize=chunksize),
                total=len(chunks),
                desc="Computing labels",
            ))

    features = np.stack([r[0] for r in results], axis=0)
    labels = np.array([r[1] for r in results], dtype=np.int64)
    return features, labels


def _compute_class_weights(
    labels: np.ndarray,
    num_classes: int,
    weight_cap: float,
) -> np.ndarray:
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    weights = np.ones(len(labels), dtype=np.float32)
    present = counts > 0
    if np.any(present):
        mean_count = counts[present].mean()
        class_w = np.ones(num_classes, dtype=np.float64)
        class_w[present] = np.clip(mean_count / counts[present], 1.0, weight_cap)
        weights = class_w[labels].astype(np.float32)
    return weights


def _xgb_device(device_str: str) -> str:
    d = device_str.strip().lower()
    if d in ("cuda", "gpu"):
        try:
            import torch
            if torch.cuda.is_available():
                return "cuda"
        except ImportError:
            pass
        return "cpu"
    if d == "auto":
        try:
            import torch
            if torch.cuda.is_available():
                return "cuda"
        except ImportError:
            pass
        return "cpu"
    return "cpu"


def export_xgb_reorder_model(
    booster: xgb.Booster,
    metadata: dict,
    output_dir: Path,
    domain: str,
) -> Path:
    reorder_dir = output_dir / "reorder"
    reorder_dir.mkdir(parents=True, exist_ok=True)

    model_path = reorder_dir / f"xgb_reorder_{domain}.json"
    booster.save_model(str(model_path))

    metadata_path = reorder_dir / f"xgb_reorder_{domain}_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"  Model saved to {model_path}")
    print(f"  Metadata saved to {metadata_path}")
    return model_path


def train_reorder_xgb(
    corpus_dir: Path | None = None,
    chunk_labels_dir: Path | None = None,
    output_dir: Path = Path("ml/weights"),
    domain: str = "text",
    n_estimators: int = 500,
    max_depth: int = 8,
    learning_rate: float = 0.05,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    min_child_weight: int = 5,
    reg_alpha: float = 0.1,
    reg_lambda: float = 1.0,
    gamma: float = 0.1,
    weight_cap: float = 3.0,
    validation_ratio: float = 0.1,
    device: str = "auto",
    block_size: int = 65536,
    max_docs: int | None = None,
    max_chunks: int | None = None,
    io_workers: int | None = None,
    parallel_workers: int | None = None,
    extended_features: bool = False,
    wandb_project: str | None = None,
    wandb_run_name: str | None = None,
    early_stopping_rounds: int = 50,
) -> None:
    if not XGBOOST_AVAILABLE:
        print("Error: xgboost is required. Install with: uv add xgboost")
        return

    domain = _normalize_domain(domain)
    chain_names = chain_names_for_domain(domain)
    chain_recipes = chain_recipes_for_domain(domain)
    num_classes = len(chain_recipes)

    print("=" * 70)
    print("NEXUS-COMPRESS ML — XGBoost Reorder Classifier")
    print("=" * 70)
    print(f"  Domain:        {domain}")
    print(f"  Num classes:   {num_classes}")
    print(f"  Chain names:   {chain_names}")
    print(f"  n_estimators:  {n_estimators}")
    print(f"  max_depth:     {max_depth}")
    print(f"  learning_rate: {learning_rate}")
    print(f"  extended_feat: {extended_features}")
    print()

    use_wandb = wandb_project is not None and WANDB_AVAILABLE
    if use_wandb:
        wandb.init(
            project=wandb_project,
            name=wandb_run_name or f"xgb_reorder_{domain}",
            config={
                "model_type": "xgboost_multiclass",
                "domain": domain,
                "n_estimators": n_estimators,
                "max_depth": max_depth,
                "learning_rate": learning_rate,
                "subsample": subsample,
                "colsample_bytree": colsample_bytree,
                "min_child_weight": min_child_weight,
                "reg_alpha": reg_alpha,
                "reg_lambda": reg_lambda,
                "gamma": gamma,
                "weight_cap": weight_cap,
                "extended_features": extended_features,
                "block_size": block_size,
                "num_classes": num_classes,
            },
        )

    if chunk_labels_dir is not None:
        print(f"Loading chunk-label dataset from {chunk_labels_dir}...")
        all_features, all_labels, info = load_reorder_chunk_label_dataset(
            Path(chunk_labels_dir),
            max_chunks=max_chunks,
            expected_domain=domain,
        )
        feature_dim = all_features.shape[1]
        print(f"  Loaded {len(all_features)} samples, feature_dim={feature_dim}")
    elif corpus_dir is not None:
        print(f"Building dataset from corpus {corpus_dir}...")
        all_features, all_labels = _build_dataset_from_corpus(
            Path(corpus_dir),
            domain=domain,
            block_size=block_size,
            max_docs=max_docs,
            max_chunks=max_chunks,
            io_workers=io_workers,
            parallel_workers=parallel_workers,
            extended_features=extended_features,
        )
        feature_dim = all_features.shape[1]
        print(f"  Built {len(all_features)} samples, feature_dim={feature_dim}")
    else:
        print("Error: provide --chunk-labels-dir or --corpus-dir")
        return

    train_idx, val_idx = split_train_val_indices(
        len(all_features), val_ratio=validation_ratio, seed=42
    )
    X_train, y_train = all_features[train_idx], all_labels[train_idx]
    X_val, y_val = all_features[val_idx], all_labels[val_idx]

    print(f"  Train: {len(X_train)}, Val: {len(X_val)}")
    print(f"  Label distribution (train): {dict(zip(*np.unique(y_train, return_counts=True)))}")
    print(f"  Label distribution (val):   {dict(zip(*np.unique(y_val, return_counts=True)))}")

    sample_weights_train = _compute_class_weights(y_train, num_classes, weight_cap)
    sample_weights_val = _compute_class_weights(y_val, num_classes, weight_cap)

    xgb_device = _xgb_device(device)
    print(f"  XGBoost device: {xgb_device}")

    dtrain = xgb.DMatrix(X_train, label=y_train, weight=sample_weights_train)
    dval = xgb.DMatrix(X_val, label=y_val, weight=sample_weights_val)

    params = {
        "objective": "multi:softprob",
        "num_class": num_classes,
        "max_depth": max_depth,
        "learning_rate": learning_rate,
        "subsample": subsample,
        "colsample_bytree": colsample_bytree,
        "min_child_weight": min_child_weight,
        "reg_alpha": reg_alpha,
        "reg_lambda": reg_lambda,
        "gamma": gamma,
        "tree_method": "hist",
        "device": xgb_device,
        "eval_metric": ["mlogloss", "merror"],
        "seed": 42,
    }

    print(f"\nTraining XGBoost ({n_estimators} rounds)...")
    t0 = time.time()

    evals_result: dict = {}
    booster = xgb.train(
        params,
        dtrain,
        num_boost_round=n_estimators,
        evals=[(dtrain, "train"), (dval, "val")],
        evals_result=evals_result,
        early_stopping_rounds=early_stopping_rounds,
        verbose_eval=50,
    )
    training_time = time.time() - t0
    print(f"  Training completed in {training_time:.1f}s")

    best_iteration = booster.best_iteration
    best_val_mlogloss = evals_result["val"]["mlogloss"][best_iteration]
    best_val_merror = evals_result["val"]["merror"][best_iteration]
    print(f"  Best iteration: {best_iteration}")
    print(f"  Best val mlogloss: {best_val_mlogloss:.4f}")
    print(f"  Best val merror:   {best_val_merror:.4f}")

    val_probs = booster.predict(dval)
    val_preds = np.argmax(val_probs, axis=1)
    val_top3 = np.argsort(val_probs, axis=1)[:, -3:]

    top1_accuracy = float(np.mean(val_preds == y_val))
    top3_hits = sum(1 for i, label in enumerate(y_val) if label in val_top3[i])
    top3_accuracy = top3_hits / len(y_val)

    print(f"\n  Validation Results:")
    print(f"    Top-1 accuracy: {top1_accuracy:.4f} ({top1_accuracy * 100:.1f}%)")
    print(f"    Top-3 accuracy: {top3_accuracy:.4f} ({top3_accuracy * 100:.1f}%)")

    per_class_correct = np.zeros(num_classes, dtype=np.int64)
    per_class_total = np.zeros(num_classes, dtype=np.int64)
    for i, (pred, true_label) in enumerate(zip(val_preds, y_val)):
        per_class_total[true_label] += 1
        if pred == true_label:
            per_class_correct[true_label] += 1

    print(f"\n  Per-class accuracy:")
    for cls_idx in range(num_classes):
        total = per_class_total[cls_idx]
        if total > 0:
            acc = per_class_correct[cls_idx] / total
            print(f"    {chain_names[cls_idx]:40s}: {acc:.3f} ({per_class_correct[cls_idx]}/{total})")

    importance = booster.get_score(importance_type="gain")
    top_features = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:15]
    print(f"\n  Top-15 feature importances (gain):")
    for fname, gain in top_features:
        print(f"    {fname:20s}: {gain:.2f}")

    if use_wandb:
        log_data = {
            "val_top1_accuracy": top1_accuracy,
            "val_top3_accuracy": top3_accuracy,
            "val_mlogloss": best_val_mlogloss,
            "val_merror": best_val_merror,
            "best_iteration": best_iteration,
            "training_time_s": training_time,
            "n_samples_train": len(X_train),
            "n_samples_val": len(X_val),
            "feature_dim": feature_dim,
        }
        for cls_idx in range(num_classes):
            total = per_class_total[cls_idx]
            if total > 0:
                log_data[f"class_acc/{chain_names[cls_idx]}"] = per_class_correct[cls_idx] / total
        wandb.log(log_data)

        try:
            confusion = wandb.plot.confusion_matrix(
                y_true=y_val.tolist(),
                preds=val_preds.tolist(),
                class_names=chain_names,
            )
            wandb.log({"confusion_matrix": confusion})
        except Exception:
            pass

    present_class_indices = sorted(set(int(l) for l in all_labels))

    metadata = {
        "model_type": "xgboost_multiclass",
        "domain": domain,
        "feature_dim": feature_dim,
        "num_classes": num_classes,
        "chain_names": chain_names,
        "chain_recipes": [
            [int(a) for a in recipe] for recipe in chain_recipes
        ],
        "present_class_indices": present_class_indices,
        "n_estimators": n_estimators,
        "best_iteration": best_iteration,
        "max_depth": max_depth,
        "learning_rate": learning_rate,
        "subsample": subsample,
        "colsample_bytree": colsample_bytree,
        "min_child_weight": min_child_weight,
        "reg_alpha": reg_alpha,
        "reg_lambda": reg_lambda,
        "gamma": gamma,
        "weight_cap": weight_cap,
        "block_size": block_size,
        "extended_features": extended_features,
        "training_time_s": round(training_time, 2),
        "val_top1_accuracy": round(top1_accuracy, 4),
        "val_top3_accuracy": round(top3_accuracy, 4),
        "val_mlogloss": round(best_val_mlogloss, 4),
        "n_train": len(X_train),
        "n_val": len(X_val),
        "label_distribution": {
            chain_names[i]: int(c) for i, c in enumerate(
                np.bincount(all_labels, minlength=num_classes)
            ) if c > 0
        },
    }

    export_xgb_reorder_model(booster, metadata, output_dir, domain)

    if use_wandb:
        wandb.finish()

    print(f"\nDone. Top-1={top1_accuracy:.1%}, Top-3={top3_accuracy:.1%}")
