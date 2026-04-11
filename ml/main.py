"""NEXUS-COMPRESS ML Training Infrastructure.

This module provides training and evaluation tools for the ML/DL models
used in the compression system.

Available commands:
- train-reorder: Train transform policy MLP (--domain text|image)
- label-chunks: Build chunk-level transform/model supervision dataset
- train-knn: Build KNN bootstrap memory for Rust runtime
- train-mondrian: Build Mondrian Forest bootstrap for Rust runtime
- train-xgb: Train XGBoost meta-selector
- train-maml: Train MAML meta-learning
- train-bpe: Train BPE merge tables
- train-rwkv-pretrain: Pre-train RWKV on next-byte prediction
- train-rwkv-maml: MAML meta-training for RWKV
- export: Export weights to Rust format
- evaluate: Evaluate compression performance
- eda: Exploratory data analysis on training corpus
"""

import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F
import typer
from tqdm import tqdm

from ml.chunk_label_dataset import build_chunk_label_dataset
from ml.export_weights import export_checkpoint
from ml.features import extract_features, extract_reorder_feature_vector
from ml.maml import MAMLConfig, train_maml_for_compression
from ml.models import LearnedReorderMLP
from ml.sampler import (
    SKIP_TRAINING_ARTIFACT_SUFFIXES,
    corpus_file_is_candidate,
)
from ml.train_knn import train as train_knn_bootstrap
from ml.train_learned_reorder import train as train_reorder_model
from ml.train_mondrian import train as train_mondrian_bootstrap
from ml.train_reorder_xgb import train_reorder_xgb as _train_reorder_xgb
from ml.train_rwkv import RWKVPretrainConfig
from ml.train_rwkv import train_rwkv_pretrain as _train_rwkv_pretrain
from ml.train_rwkv_maml import RWKVMAMLConfig
from ml.train_rwkv_maml import train_rwkv_maml as _train_rwkv_maml
from ml.train_xgboost import train_xgboost_meta_selector

if TYPE_CHECKING:
    pass

app = typer.Typer(help="NEXUS-COMPRESS ML Training Infrastructure")


@app.command()
def train_reorder(
    corpus_dir: Path | None = typer.Option(
        None,
        "--corpus-dir",
        "-c",
        help="Directory with corpus files; optional when --chunk-labels-dir is provided",
    ),
    output_dir: Path = typer.Option(
        Path("./weights"), "--output-dir", "-o", help="Output directory"
    ),
    epochs: int = typer.Option(100, "--epochs", "-e", help="Training epochs"),
    batch_size: int = typer.Option(512, "--batch-size", "-b", help="Batch size"),
    hidden_dim: int = typer.Option(96, "--hidden-dim", help="Hidden layer dimension"),
    learning_rate: float = typer.Option(0.001, "--lr", help="Learning rate"),
    sampler_seed: int | None = typer.Option(
        None,
        "--sampler-seed",
        help="RNG seed base for balanced image-source sampling",
    ),
    device: str = typer.Option(
        "auto",
        "--device",
        "-d",
        help="PyTorch device: auto (cuda>mps>cpu), cuda, mps, or cpu",
    ),
    dataset_workers: int | None = typer.Option(
        None,
        "--dataset-workers",
        help="Parallel workers for chunk labeling (default: min(32, CPUs)); use 1 to disable",
    ),
    dataset_parallel: str = typer.Option(
        "auto",
        "--dataset-parallel",
        help="auto: threads if GIL disabled (e.g. 3.13t), else processes; or thread|process",
    ),
    io_workers: int | None = typer.Option(
        8,
        "--io-workers",
        help="Threads for reading corpus files into chunks (default: min(8, CPUs))",
    ),
    cache_dir: Path = typer.Option(
        Path("./cache"),
        "--cache-dir",
        help="Directory for caching preprocessed chunks",
    ),
    val_ratio: float = typer.Option(
        0.1,
        "--val-ratio",
        help="Validation set ratio (0-1)",
    ),
    wandb_project: str | None = typer.Option(
        "nexus-compress",
        "--wandb-project",
        help="Weights & Biases project name (None to disable logging)",
    ),
    wandb_run_name: str | None = typer.Option(
        None,
        "--wandb-run-name",
        help="Weights & Biases run name",
    ),
    log_interval: int = typer.Option(
        1,
        "--log-interval",
        help="Log metrics every N epochs",
    ),
    max_docs: int | None = typer.Option(
        None,
        "--max-docs",
        "-n",
        help="Maximum number of documents to use (limits dataset size)",
    ),
    max_chunks: int | None = typer.Option(
        None,
        "--max-chunks",
        help="Maximum number of chunks or decoded image samples to use for training",
    ),
    epoch_sample_ratio: float = typer.Option(
        0.7,
        "--epoch-sample-ratio",
        help="Fraction of cached training chunks or samples to use each epoch (0-1).",
    ),
    label_smoothing: float = typer.Option(
        0.05,
        "--label-smoothing",
        help="Label smoothing for cross-entropy training",
    ),
    patience: int = typer.Option(
        0,
        "--patience",
        help="Early stopping patience in steps (0 = disabled)",
    ),
    min_delta: float = typer.Option(
        1e-4,
        "--min-delta",
        help="Minimum EMA improvement for early stopping",
    ),
    domain: str = typer.Option(
        "text",
        "--domain",
        help="Training domain: 'text' for text/binary, 'image' for decoded image-native transforms, 'random' for near-random/high-entropy data (always identity transform)",
    ),
    weight_cap: float = typer.Option(
        3.0,
        "--weight-cap",
        help="Max per-class weight multiplier (clips inverse-frequency weights). Default 3.0.",
    ),
    chunk_labels_dir: Path | None = typer.Option(
        None,
        "--chunk-labels-dir",
        help="Directory produced by label-chunks; when set, trains from chunk_labels supervision",
    ),
    use_soft_labels: bool = typer.Option(
        False,
        "--soft-labels",
        help="Use soft-label training (KLDiv) instead of hard cross-entropy",
    ),
    soft_label_temperature: float = typer.Option(
        3.0,
        "--soft-label-temp",
        help="Temperature for soft-label smoothing (higher = softer)",
    ),
    mixup_alpha: float = typer.Option(
        0.0,
        "--mixup-alpha",
        help="Mixup alpha parameter (0 = disabled, typical: 0.2–0.4)",
    ),
    warmup_epochs: int = typer.Option(
        5,
        "--warmup-epochs",
        help="Number of linear warmup epochs for cosine LR scheduler",
    ),
    dropout: float = typer.Option(
        0.1,
        "--dropout",
        help="Dropout rate for the MLP model (0 = disabled)",
    ),
) -> None:
    """Train the transform-chain MLP using empirical evaluation."""
    train_reorder_model(
        corpus_dir=corpus_dir,
        output_dir=output_dir,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        hidden_dim=hidden_dim,
        sampler_seed=sampler_seed,
        device=device,
        dataset_workers=dataset_workers,
        dataset_parallel=dataset_parallel,
        io_workers=io_workers,
        cache_dir=cache_dir,
        val_ratio=val_ratio,
        wandb_project=wandb_project,
        wandb_run_name=wandb_run_name,
        log_interval=log_interval,
        max_docs=max_docs,
        max_chunks=max_chunks,
        epoch_sample_ratio=epoch_sample_ratio,
        label_smoothing=label_smoothing,
        patience=patience,
        min_delta=min_delta,
        domain=domain,
        weight_cap=weight_cap,
        chunk_labels_dir=chunk_labels_dir,
        use_soft_labels=use_soft_labels,
        soft_label_temperature=soft_label_temperature,
        mixup_alpha=mixup_alpha,
        warmup_epochs=warmup_epochs,
        dropout=dropout,
    )


@app.command()
def train_reorder_xgb(
    corpus_dir: Path | None = typer.Option(
        None,
        "--corpus-dir",
        "-c",
        help="Directory with corpus files; optional when --chunk-labels-dir is provided",
    ),
    chunk_labels_dir: Path | None = typer.Option(
        None,
        "--chunk-labels-dir",
        help="Directory produced by label-chunks; when set, trains from saved supervision data",
    ),
    output_dir: Path = typer.Option(
        Path("ml/weights"), "--output-dir", "-o", help="Output directory for weights"
    ),
    domain: str = typer.Option(
        "text",
        "--domain",
        help="Training domain: 'text' for text/binary transforms",
    ),
    n_estimators: int = typer.Option(500, "--n-estimators", help="Number of boosting rounds"),
    max_depth: int = typer.Option(8, "--max-depth", help="Maximum tree depth"),
    learning_rate: float = typer.Option(0.05, "--lr", help="XGBoost learning rate"),
    subsample: float = typer.Option(0.8, "--subsample", help="Row subsampling ratio"),
    colsample_bytree: float = typer.Option(
        0.8, "--colsample-bytree", help="Column subsampling per tree"
    ),
    min_child_weight: int = typer.Option(5, "--min-child-weight", help="Minimum child weight"),
    reg_alpha: float = typer.Option(0.1, "--reg-alpha", help="L1 regularization"),
    reg_lambda: float = typer.Option(1.0, "--reg-lambda", help="L2 regularization"),
    gamma: float = typer.Option(0.1, "--gamma", help="Min split loss reduction"),
    weight_cap: float = typer.Option(
        3.0,
        "--weight-cap",
        help="Max per-class weight multiplier",
    ),
    validation_ratio: float = typer.Option(
        0.1, "--validation-ratio", help="Validation split ratio"
    ),
    device: str = typer.Option(
        "auto", "--device", "-d", help="XGBoost device: auto, cpu, or cuda"
    ),
    block_size: int = typer.Option(65536, "--block-size", help="Chunk size for corpus mode"),
    max_docs: int | None = typer.Option(
        None, "--max-docs", "-n", help="Maximum number of documents"
    ),
    max_chunks: int | None = typer.Option(
        None, "--max-chunks", help="Maximum number of chunks"
    ),
    io_workers: int | None = typer.Option(None, "--io-workers", help="Parallel I/O workers"),
    parallel_workers: int | None = typer.Option(
        None, "--parallel-workers", help="Parallel labeling workers"
    ),
    extended_features: bool = typer.Option(
        False, "--extended-features", help="Use 48-dim extended feature set"
    ),
    wandb_project: str | None = typer.Option(
        "nexus-compress", "--wandb-project", help="W&B project name"
    ),
    wandb_run_name: str | None = typer.Option(
        None, "--wandb-run-name", help="W&B run name"
    ),
    early_stopping_rounds: int = typer.Option(
        50, "--early-stopping-rounds", help="Early stopping patience"
    ),
) -> None:
    """Train XGBoost multiclass classifier for transform-chain selection."""
    _train_reorder_xgb(
        corpus_dir=corpus_dir,
        chunk_labels_dir=chunk_labels_dir,
        output_dir=output_dir,
        domain=domain,
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        min_child_weight=min_child_weight,
        reg_alpha=reg_alpha,
        reg_lambda=reg_lambda,
        gamma=gamma,
        weight_cap=weight_cap,
        validation_ratio=validation_ratio,
        device=device,
        block_size=block_size,
        max_docs=max_docs,
        max_chunks=max_chunks,
        io_workers=io_workers,
        parallel_workers=parallel_workers,
        extended_features=extended_features,
        wandb_project=wandb_project,
        wandb_run_name=wandb_run_name,
        early_stopping_rounds=early_stopping_rounds,
    )


@app.command()
def label_chunks(
    corpus_dir: Path = typer.Option(
        Path("./train-data"),
        "--corpus-dir",
        "-c",
        help="Directory with corpus files",
    ),
    output_dir: Path = typer.Option(
        Path("./eda_output/chunk_labels"),
        "--output-dir",
        "-o",
        help="Directory for labeled datasets and analysis outputs",
    ),
    domain: str = typer.Option(
        "text",
        "--domain",
        help="Chunk-label domain: text, image, or random",
    ),
    block_size: int = typer.Option(
        65_536,
        "--block-size",
        help="Chunk size in bytes",
    ),
    min_chunk_size: int = typer.Option(
        1_024,
        "--min-chunk-size",
        help="Minimum chunk size to keep",
    ),
    max_docs: int | None = typer.Option(
        None,
        "--max-docs",
        help="Maximum number of files to scan",
    ),
    max_chunks: int | None = typer.Option(
        None,
        "--max-chunks",
        help="Maximum number of chunks to evaluate",
    ),
    objective: str = typer.Option(
        "balanced",
        "--objective",
        help="Pair scoring objective: balanced, ratio, or speed",
    ),
    workers: int | None = typer.Option(
        None,
        "--workers",
        help="Parallel workers for chunk evaluation",
    ),
    parallel_mode: str = typer.Option(
        "auto",
        "--parallel-mode",
        help="auto, thread, or process",
    ),
) -> None:
    """Build a chunk-level transform/model labeling dataset and analysis pack."""
    typer.echo("=" * 70)
    typer.echo("NEXUS-COMPRESS ML - Chunk Label Dataset")
    typer.echo("=" * 70)

    try:
        artifacts = build_chunk_label_dataset(
            corpus_dir=corpus_dir,
            output_dir=output_dir,
            domain=domain,
            block_size=block_size,
            min_chunk_size=min_chunk_size,
            max_docs=max_docs,
            max_chunks=max_chunks,
            objective=objective,
            workers=workers,
            parallel_mode=parallel_mode,
        )
        typer.echo(f"\nGenerated chunk-label dataset in {output_dir.resolve()}")
        typer.echo(f"Summary report: {artifacts['analysis_summary']}")
        typer.echo(f"Chunk labels: {artifacts['chunk_labels_csv']}")
    except Exception as e:
        typer.echo(f"Error during chunk labeling: {e}", err=True)
        raise typer.Exit(1)


@app.command()
def train_knn(
    corpus_dir: Path = typer.Option(..., "--corpus-dir", "-c", help="Directory with corpus files"),
    output_dir: Path = typer.Option(
        Path("ml/weights/knn"), "--output-dir", "-o", help="Output directory"
    ),
    window_size: int = typer.Option(4096, "--window-size", help="Runtime/bootstrap window size"),
    k: int = typer.Option(16, "--k", help="Base K value"),
    adaptive_k: bool = typer.Option(True, "--adaptive-k/--fixed-k", help="Enable adaptive K"),
    min_k: int = typer.Option(4, "--min-k", help="Minimum adaptive K"),
    max_k: int = typer.Option(32, "--max-k", help="Maximum adaptive K"),
    sample_stride: int = typer.Option(
        32,
        "--sample-stride",
        help="Sample every Nth byte position while still updating context on all bytes",
    ),
    max_docs: int | None = typer.Option(
        None,
        "--max-docs",
        help="Maximum number of source documents to scan",
    ),
    max_samples: int | None = typer.Option(
        200_000,
        "--max-samples",
        help="Maximum sampled training positions",
    ),
    seed: int = typer.Option(0, "--seed", help="Reservoir sampling seed"),
    wandb_project: str | None = typer.Option(
        None,
        "--wandb-project",
        help="Weights & Biases project name",
    ),
    wandb_run_name: str | None = typer.Option(
        None,
        "--wandb-run-name",
        help="Weights & Biases run name",
    ),
) -> None:
    """Build and export a bootstrapped KNN memory bank for the Rust runtime."""
    train_knn_bootstrap(
        corpus_dir=corpus_dir,
        output_dir=output_dir,
        window_size=window_size,
        k=k,
        adaptive_k=adaptive_k,
        min_k=min_k,
        max_k=max_k,
        sample_stride=sample_stride,
        max_docs=max_docs,
        max_samples=max_samples,
        seed=seed,
        wandb_project=wandb_project,
        wandb_run_name=wandb_run_name,
    )


@app.command()
def train_mondrian(
    corpus_dir: Path = typer.Option(..., "--corpus-dir", "-c", help="Directory with corpus files"),
    output_dir: Path = typer.Option(
        Path("ml/weights/mondrian"), "--output-dir", "-o", help="Output directory"
    ),
    n_trees: int = typer.Option(10, "--n-trees", help="Number of trees in the forest"),
    discount_param: float = typer.Option(
        10.0, "--discount-param", help="Mondrian discount parameter"
    ),
    max_depth: int = typer.Option(20, "--max-depth", help="Maximum tree depth"),
    drift_threshold: float = typer.Option(
        0.15, "--drift-threshold", help="Drift detection threshold"
    ),
    ema_alpha: float = typer.Option(0.01, "--ema-alpha", help="Drift EMA smoothing factor"),
    min_samples_before_drift: int = typer.Option(
        100,
        "--min-samples-before-drift",
        help="Warm-up samples before drift detection can fire",
    ),
    sample_stride: int = typer.Option(
        32,
        "--sample-stride",
        help="Sample every Nth byte position while still updating context on all bytes",
    ),
    max_docs: int | None = typer.Option(
        None,
        "--max-docs",
        help="Maximum number of source documents to scan",
    ),
    max_samples: int | None = typer.Option(
        200_000,
        "--max-samples",
        help="Maximum sampled training positions",
    ),
    seed: int = typer.Option(0, "--seed", help="Deterministic export/runtime seed"),
    wandb_project: str | None = typer.Option(
        None,
        "--wandb-project",
        help="Weights & Biases project name",
    ),
    wandb_run_name: str | None = typer.Option(
        None,
        "--wandb-run-name",
        help="Weights & Biases run name",
    ),
) -> None:
    """Build and export a bootstrapped Mondrian Forest for the Rust runtime."""
    train_mondrian_bootstrap(
        corpus_dir=corpus_dir,
        output_dir=output_dir,
        n_trees=n_trees,
        discount_param=discount_param,
        max_depth=max_depth,
        drift_threshold=drift_threshold,
        ema_alpha=ema_alpha,
        min_samples_before_drift=min_samples_before_drift,
        sample_stride=sample_stride,
        max_docs=max_docs,
        max_samples=max_samples,
        seed=seed,
        wandb_project=wandb_project,
        wandb_run_name=wandb_run_name,
    )


@app.command()
def train_bpe(
    corpus_dir: Path = typer.Option(..., "--corpus-dir", "-c", help="Directory with corpus files"),
    output_file: Path = typer.Option(
        Path("./weights/bpe_merges.bin"), "--output", "-o", help="Output file"
    ),
    num_merges: int = typer.Option(256, "--num-merges", "-n", help="Maximum merge operations"),
    min_freq: int = typer.Option(3, "--min-freq", "-m", help="Minimum frequency for merge"),
) -> None:
    """Train BPE merge tables on corpus."""

    corpus_files = sorted(corpus_dir.rglob("*"))
    corpus_files = [
        f for f in corpus_files if corpus_file_is_candidate(f, SKIP_TRAINING_ARTIFACT_SUFFIXES)
    ]

    if not corpus_files:
        typer.echo("No corpus files found, using default merges", err=True)
        merges = _default_bpe_merges()
    else:
        typer.echo(f"Training BPE on {len(corpus_files)} files...")

        all_data = bytearray()
        for path in tqdm(corpus_files, desc="Loading corpus"):
            try:
                all_data.extend(path.read_bytes())
            except Exception:
                continue

        merges = _train_bpe_merges(bytes(all_data), num_merges, min_freq)

    typer.echo(f"Learned {len(merges)} merge rules")

    output_file.parent.mkdir(parents=True, exist_ok=True)
    serialized = _serialize_merges(merges)
    output_file.write_bytes(serialized)
    typer.echo(f"Saved to {output_file}")


def _train_bpe_merges(data: bytes, num_merges: int, min_freq: int) -> list[tuple[int, int]]:
    """Train BPE merges on byte data."""
    from collections import Counter

    words = [tuple(data)]
    merges = []
    next_token = 256

    for _ in tqdm(range(num_merges), desc="Computing merges"):
        pair_counts: Counter = Counter()
        for word in words:
            for i in range(len(word) - 1):
                pair_counts[(word[i], word[i + 1])] += 1

        pair_counts = Counter({k: v for k, v in pair_counts.items() if v >= min_freq})

        if not pair_counts:
            break

        best_pair = max(pair_counts, key=pair_counts.get)
        merges.append(best_pair)

        new_words = []
        for word in words:
            new_word = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == best_pair[0] and word[i + 1] == best_pair[1]:
                    new_word.append(next_token)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            new_words.append(tuple(new_word))
        words = new_words
        next_token += 1

    return merges


def _default_bpe_merges() -> list[tuple[int, int]]:
    """Return default BPE merges for English text."""
    return [
        (ord("t"), ord("h")),
        (ord("h"), ord("e")),
        (ord("i"), ord("n")),
        (ord("e"), ord("r")),
        (ord("a"), ord("n")),
        (ord("r"), ord("e")),
        (ord("o"), ord("n")),
        (ord("e"), ord("s")),
        (ord("s"), ord("t")),
        (ord("e"), ord("n")),
        (ord("a"), ord("t")),
        (ord("e"), ord("d")),
        (ord("o"), ord("r")),
        (ord("n"), ord("d")),
        (ord("t"), ord("i")),
    ]


def _serialize_merges(merges: list[tuple[int, int]]) -> bytes:
    """Serialize merges to binary format."""
    data = bytearray()
    data.extend(len(merges).to_bytes(2, "little"))
    for left, right in merges:
        data.extend(left.to_bytes(2, "little"))
        data.extend(right.to_bytes(2, "little"))
    return bytes(data)


@app.command()
def export(
    input_file: Path = typer.Option(..., "--input", "-i", help="PyTorch checkpoint file"),
    output_dir: Path = typer.Option(
        Path("./weights"), "--output-dir", "-o", help="Output directory"
    ),
    model_name: str | None = typer.Option(
        None,
        "--name",
        "-n",
        help="Output name prefix; defaults to the checkpoint stem, or domain_learned_reorder for learned reorder",
    ),
    model_kind: str = typer.Option(
        "auto",
        "--kind",
        help="Export mode: auto, generic, or learned-reorder",
    ),
    metadata_path: Path | None = typer.Option(
        None,
        "--metadata",
        help="Optional learned-reorder metadata JSON with present_class_indices",
    ),
    domain: str | None = typer.Option(
        None,
        "--domain",
        help="Optional learned-reorder domain override: text or image",
    ),
) -> None:
    """Export PyTorch weights to Rust-compatible format."""
    export_checkpoint(
        input_file,
        output_dir,
        model_name=model_name,
        model_kind=model_kind,
        metadata_path=metadata_path,
        domain=domain,
    )


@app.command()
def evaluate(
    compressed_file: Path = typer.Option(..., "--compressed", "-c", help="Compressed file"),
    original_file: Path = typer.Option(..., "--original", "-o", help="Original file"),
) -> None:
    """Evaluate compression performance metrics."""
    compressed = compressed_file.read_bytes()
    original = original_file.read_bytes()

    original_size = len(original)
    compressed_size = len(compressed)
    ratio = compressed_size / original_size if original_size > 0 else 0
    bits_per_byte = (compressed_size * 8) / original_size if original_size > 0 else 0
    savings = (1 - ratio) * 100 if ratio <= 1 else 0

    typer.echo("\nCompression Metrics:")
    typer.echo(f"  Original size:     {original_size:,} bytes")
    typer.echo(f"  Compressed size:   {compressed_size:,} bytes")
    typer.echo(f"  Compression ratio: {ratio:.4f}")
    typer.echo(f"  Bits per byte:     {bits_per_byte:.2f}")
    typer.echo(f"  Space savings:     {savings:.1f}%")


@app.command()
def inference(
    model_path: Path = typer.Option(..., "--model", "-m", help="Path to trained model (.pt file)"),
    files: list[Path] = typer.Argument(..., help="Files to run inference on"),
    chunk_size: int = typer.Option(4096, "--chunk-size", "-c", help="Chunk size for processing"),
) -> None:
    """Run inference on files and output predictions with confidences."""

    if not model_path.exists():
        typer.echo(f"Error: Model not found at {model_path}", err=True)
        raise typer.Exit(1)

    # Load model
    typer.echo(f"Loading model from {model_path}...")
    checkpoint = torch.load(model_path, map_location="cpu")

    hidden_dim = int(checkpoint["layer1.weight"].shape[0])
    num_chains = int(checkpoint["output.weight"].shape[0])
    model = LearnedReorderMLP(input_dim=34, hidden_dim=hidden_dim, num_classes=num_chains)
    model.load_state_dict(checkpoint)
    model.eval()

    # Resolve metadata: prefer domain-prefixed file, fall back to legacy name
    metadata_path = model_path.parent / "learned_reorder_metadata.json"
    model_domain = None
    for candidate_domain in ("text", "image"):
        if model_path.stem.startswith(f"{candidate_domain}_"):
            model_domain = candidate_domain
            break
    if model_domain is not None:
        domain_metadata = model_path.parent / f"{model_domain}_learned_reorder_metadata.json"
        if domain_metadata.exists():
            metadata_path = domain_metadata
    else:
        domain_meta_candidates = sorted(model_path.parent.glob("*_learned_reorder_metadata.json"))
        if domain_meta_candidates:
            metadata_path = domain_meta_candidates[0]

    chain_names = [f"chain_{idx}" for idx in range(num_chains)]
    chain_recipes: list[list[str]] = [[] for _ in range(num_chains)]
    present_class_indices: list[int] = list(range(num_chains))
    temperature: float = 1.0
    if metadata_path.exists():
        with metadata_path.open() as handle:
            metadata = json.load(handle)
        chain_names = metadata.get("chain_names", chain_names)[:num_chains]
        chain_recipes = metadata.get("chain_recipes", chain_recipes)[:num_chains]
        present_class_indices = metadata.get("present_class_indices", present_class_indices)
        temperature = float(metadata.get("temperature", 1.0))

    logit_mask = torch.full((num_chains,), float("-inf"))
    for idx in present_class_indices:
        if idx < num_chains:
            logit_mask[idx] = 0.0
    temperature_tensor = torch.tensor(temperature)
    typer.echo(
        f"Temperature: {temperature:.4f} {'(calibrated)' if temperature != 1.0 else '(uncalibrated)'}"
    )

    typer.echo("\n" + "=" * 70)
    typer.echo("INFERENCE RESULTS")
    typer.echo("=" * 70)

    for file_path in files[:4]:  # Limit to 4 files
        if not file_path.exists():
            typer.echo(f"\nWarning: File not found: {file_path}", err=True)
            continue

        typer.echo(f"\n{'─' * 70}")
        typer.echo(f"FILE: {file_path}")
        typer.echo(f"{'─' * 70}")

        try:
            data = file_path.read_bytes()
        except Exception as e:
            typer.echo(f"Error reading file: {e}", err=True)
            continue

        file_size = len(data)
        typer.echo(f"Size: {file_size:,} bytes")

        if file_size == 0:
            typer.echo("Empty file, skipping.")
            continue

        # Process file in chunks
        num_chunks = max(1, file_size // chunk_size)
        chunk_results = []

        for i in range(num_chunks):
            start = i * chunk_size
            end = min(start + chunk_size, file_size)
            chunk = data[start:end]

            if len(chunk) < 64:
                continue

            # Extract features and predict
            feat = extract_features(chunk)
            vec = extract_reorder_feature_vector(chunk)
            features_tensor = torch.tensor(vec, dtype=torch.float32).unsqueeze(0)

            with torch.no_grad():
                logits = (model(features_tensor).squeeze(0) + logit_mask) / temperature_tensor
                probs = F.softmax(logits, dim=-1).numpy()

            chunk_results.append(
                {
                    "chunk": i,
                    "entropy": feat["entropy"],
                    "text_ratio": feat["text_ratio"],
                    "block_type": feat["block_type"].name,
                    "predictions": probs,
                }
            )

        if not chunk_results:
            typer.echo("No valid chunks to analyze.")
            continue

        # Display results for each chunk
        typer.echo(f"\nAnalyzed {len(chunk_results)} chunk(s) of {chunk_size} bytes:")
        typer.echo()

        # Header
        header = (
            f"{'Chunk':>6} | {'Entropy':>8} | {'Text%':>6} | {'Type':>12} | Top chain predictions"
        )
        typer.echo(header)
        typer.echo("─" * len(header))

        for result in chunk_results:  # Show first 5 chunks
            probs = result["predictions"]
            top_indices = np.argsort(probs)[::-1][:3]
            pred_str = " ".join(
                [f"{chain_names[j]}:{probs[j]:.2f}" for j in top_indices if probs[j] > 0.05]
            )

            typer.echo(
                f"{result['chunk']:>6} | "
                f"{result['entropy']:>8.2f} | "
                f"{result['text_ratio'] * 100:>5.1f}% | "
                f"{result['block_type']:>12} | "
                f"{pred_str if pred_str else '(none)'}"
            )

        # Aggregate predictions across all chunks
        all_probs = np.stack([r["predictions"] for r in chunk_results])
        mean_probs = np.mean(all_probs, axis=0)
        max_probs = np.max(all_probs, axis=0)
        std_probs = np.std(all_probs, axis=0)

        typer.echo(f"\n{'─' * 70}")
        typer.echo("AGGREGATE PREDICTIONS (across all chunks):")
        typer.echo(f"{'─' * 70}")

        # Sort by confidence within present classes only
        present_set = set(present_class_indices)
        sorted_indices = [i for i in np.argsort(mean_probs)[::-1] if i in present_set]

        typer.echo(f"\n{'Chain':<32} {'Mean':>8} {'Max':>8} {'Std':>8} {'Recipe'}")
        typer.echo("─" * 55)

        for idx in sorted_indices[: min(10, len(present_class_indices))]:
            recipe = " -> ".join(chain_recipes[idx]) if chain_recipes[idx] else "identity"
            typer.echo(
                f"{chain_names[idx]:<32} "
                f"{mean_probs[idx]:>8.3f} "
                f"{max_probs[idx]:>8.3f} "
                f"{std_probs[idx]:>8.3f} "
                f"{recipe}"
            )

        best_idx = int(sorted_indices[0])
        recommended_recipe = (
            " -> ".join(chain_recipes[best_idx]) if chain_recipes[best_idx] else "identity"
        )
        typer.echo(f"\nRecommended chain: {chain_names[best_idx]} ({recommended_recipe})")

        # Confidence statistics
        avg_confidence = np.mean(mean_probs)
        typer.echo(f"Average confidence: {avg_confidence:.3f}")

        typer.echo("\n" + "=" * 70)
    typer.echo("INFERENCE COMPLETE")
    typer.echo("=" * 70)


@app.command()
def train_xgb(
    corpus_dir: Path | None = typer.Option(
        None,
        "--corpus-dir",
        "-c",
        help="Directory with corpus files; optional when --chunk-labels-dir is provided",
    ),
    output_dir: Path = typer.Option(
        Path("./weights"), "--output-dir", "-o", help="Output directory"
    ),
    n_estimators: int = typer.Option(200, "--n-estimators", help="Number of boosting rounds"),
    max_depth: int = typer.Option(6, "--max-depth", help="Maximum tree depth"),
    learning_rate: float = typer.Option(0.1, "--lr", help="Learning rate"),
    sample_rate: float = typer.Option(
        0.1, "--sample-rate", help="Sampling rate for legacy simulated training examples"
    ),
    max_files: int | None = typer.Option(
        None,
        "--max-files",
        help="Maximum number of corpus files to load (default: all)",
    ),
    mode: str = typer.Option(
        "empirical-models",
        "--mode",
        help="empirical-models or legacy-simulated-bytes",
    ),
    block_size: int = typer.Option(
        32_768,
        "--block-size",
        help="Chunk size for empirical model training",
    ),
    max_docs: int | None = typer.Option(
        None,
        "--max-docs",
        help="Maximum number of source documents to load",
    ),
    max_chunks: int | None = typer.Option(
        None,
        "--max-chunks",
        help="Maximum number of chunks to evaluate empirically",
    ),
    objective: str = typer.Option(
        "balanced",
        "--objective",
        help="Empirical candidate scoring objective: balanced, ratio, or speed",
    ),
    validation_ratio: float = typer.Option(
        0.2,
        "--validation-ratio",
        help="Validation split ratio for empirical training",
    ),
    top_k: int = typer.Option(
        3,
        "--top-k",
        help="Top-k hit-rate to report on validation data",
    ),
    transform_mode: str = typer.Option(
        "learned-reorder",
        "--transform-mode",
        help="Transform stage for empirical training: learned-reorder or raw",
    ),
    device: str = typer.Option(
        "auto",
        "--device",
        help="XGBoost training device: auto, cpu, or cuda",
    ),
    io_workers: int | None = typer.Option(None, "--io-workers", help="Parallel workers for I/O"),
    parallel_mode: str = typer.Option("auto", "--parallel-mode", help="auto, thread, or process"),
    cache_dir: Path = typer.Option(Path("./cache"), "--cache-dir", help="Directory for caching"),
    wandb_project: str | None = typer.Option(
        "nexus-compress", "--wandb-project", help="W&B project name"
    ),
    wandb_run_name: str | None = typer.Option(None, "--wandb-run-name", help="W&B run name"),
    chunk_labels_dir: Path | None = typer.Option(
        None,
        "--chunk-labels-dir",
        help="Directory produced by label-chunks; when set, trains from saved chunk/chain/model metrics",
    ),
) -> None:
    """Train XGBoost meta-selector for model confidence weighting."""
    train_xgboost_meta_selector(
        corpus_dir=corpus_dir,
        output_dir=output_dir,
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        sample_rate=sample_rate,
        max_files=max_files,
        mode=mode,
        block_size=block_size,
        max_docs=max_docs,
        max_chunks=max_chunks,
        objective=objective,
        validation_ratio=validation_ratio,
        top_k=top_k,
        transform_mode=transform_mode,
        device=device,
        io_workers=io_workers,
        parallel_mode=parallel_mode,
        cache_dir=cache_dir,
        wandb_project=wandb_project,
        wandb_run_name=wandb_run_name,
        chunk_labels_dir=chunk_labels_dir,
    )


@app.command()
def train_rwkv_pretrain(
    corpus_dir: Path = typer.Option(..., "--corpus-dir", "-c", help="Directory with corpus files"),
    output_dir: Path = typer.Option(
        Path("./weights"), "--output-dir", "-o", help="Output directory"
    ),
    d_model: int = typer.Option(128, "--d-model", help="Model dimension"),
    num_layers: int = typer.Option(2, "--num-layers", help="Number of RWKV layers"),
    hidden_factor: int = typer.Option(4, "--hidden-factor", help="Channel mix hidden factor"),
    batch_size: int = typer.Option(64, "--batch-size", "-b", help="Batch size"),
    seq_len: int = typer.Option(256, "--seq-len", help="Sequence length"),
    learning_rate: float = typer.Option(1e-3, "--lr", help="Learning rate"),
    num_epochs: int = typer.Option(10, "--epochs", help="Number of epochs"),
    log_interval: int = typer.Option(100, "--log-interval", help="Log every N steps"),
    device: str = typer.Option("auto", "--device", "-d", help="PyTorch device"),
    wandb_project: str | None = typer.Option(None, "--wandb-project", help="W&B project name"),
    wandb_run_name: str | None = typer.Option(None, "--wandb-run-name", help="W&B run name"),
    patience: int = typer.Option(
        0, "--patience", help="Early stopping patience in steps (0 = disabled)"
    ),
    min_delta: float = typer.Option(
        1e-4, "--min-delta", help="Minimum EMA improvement for early stopping"
    ),
) -> None:
    """Pre-train RWKV on next-byte prediction."""
    config = RWKVPretrainConfig(
        d_model=d_model,
        num_layers=num_layers,
        hidden_factor=hidden_factor,
        batch_size=batch_size,
        seq_len=seq_len,
        learning_rate=learning_rate,
        num_epochs=num_epochs,
        log_interval=log_interval,
        device=device,
        patience=patience,
        min_delta=min_delta,
    )

    _train_rwkv_pretrain(
        corpus_dir=corpus_dir,
        output_dir=output_dir,
        config=config,
        wandb_project=wandb_project,
        wandb_run_name=wandb_run_name,
    )


@app.command()
def train_rwkv_maml(
    corpus_dir: Path = typer.Option(..., "--corpus-dir", "-c", help="Directory with corpus files"),
    pretrained: Path | None = typer.Option(None, "--pretrained", help="Pre-trained checkpoint"),
    output_dir: Path = typer.Option(
        Path("./weights"), "--output-dir", "-o", help="Output directory"
    ),
    model_size: str = typer.Option("tiny", "--model-size", help="Model size: tiny or medium"),
    inner_lr: float = typer.Option(1e-3, "--inner-lr", help="Inner loop learning rate"),
    outer_lr: float = typer.Option(1e-4, "--outer-lr", help="Outer loop learning rate"),
    inner_steps: int = typer.Option(5, "--inner-steps", help="Number of inner loop steps"),
    meta_batch_size: int = typer.Option(4, "--meta-batch-size", help="Meta batch size"),
    num_epochs: int = typer.Option(50, "--epochs", help="Number of meta-training epochs"),
    io_workers: int | None = typer.Option(None, "--io-workers", help="Parallel workers"),
    parallel_mode: str = typer.Option("auto", "--parallel-mode", help="auto/thread/process"),
    wandb_project: str | None = typer.Option(None, "--wandb-project", help="W&B project name"),
    wandb_run_name: str | None = typer.Option(None, "--wandb-run-name", help="W&B run name"),
    log_interval: int = typer.Option(10, "--log-interval", help="Log every N epochs"),
    patience: int = typer.Option(
        0, "--patience", help="Early stopping patience in meta-steps (0 = disabled)"
    ),
    min_delta: float = typer.Option(
        1e-4, "--min-delta", help="Minimum EMA improvement for early stopping"
    ),
) -> None:
    """MAML meta-training for RWKV time-decay parameters."""
    config = RWKVMAMLConfig(
        inner_lr=inner_lr,
        outer_lr=outer_lr,
        inner_steps=inner_steps,
        meta_batch_size=meta_batch_size,
        num_epochs=num_epochs,
        patience=patience,
        min_delta=min_delta,
    )

    _train_rwkv_maml(
        corpus_dir=corpus_dir,
        pretrained_path=pretrained,
        output_dir=output_dir,
        config=config,
        model_size=model_size,
        io_workers=io_workers,
        parallel_mode=parallel_mode,
        wandb_project=wandb_project,
        wandb_run_name=wandb_run_name,
        log_interval=log_interval,
    )


@app.command()
def train_maml(
    corpus_dir: Path = typer.Option(..., "--corpus-dir", "-c", help="Directory with corpus files"),
    output_dir: Path = typer.Option(
        Path("./weights"), "--output-dir", "-o", help="Output directory"
    ),
    inner_lr: float = typer.Option(1e-3, "--inner-lr", help="Inner loop learning rate"),
    outer_lr: float = typer.Option(1e-4, "--outer-lr", help="Outer loop learning rate"),
    inner_steps: int = typer.Option(5, "--inner-steps", help="Number of inner loop steps"),
    meta_batch_size: int = typer.Option(4, "--meta-batch-size", help="Meta batch size"),
    num_epochs: int = typer.Option(100, "--epochs", help="Number of meta-training epochs"),
    io_workers: int | None = typer.Option(None, "--io-workers", help="Parallel workers for I/O"),
    parallel_mode: str = typer.Option("auto", "--parallel-mode", help="auto, thread, or process"),
    log_interval: int = typer.Option(10, "--log-interval", help="Log every N epochs"),
    wandb_project: str | None = typer.Option(None, "--wandb-project", help="W&B project name"),
    wandb_run_name: str | None = typer.Option(None, "--wandb-run-name", help="W&B run name"),
) -> None:
    """Train MAML for fast cold-start adaptation."""
    from ml.models import GatedMLPMixer, NeuralAPM, RWKVTiny

    models = {
        "gated_mixer": GatedMLPMixer(num_models=14, hidden_dim=64),
        "neural_apm": NeuralAPM(input_dim=8, hidden_dim=16),
        "rwkv": RWKVTiny(vocab_size=256, d_model=128, num_layers=2),
    }

    config = MAMLConfig(
        inner_lr=inner_lr,
        outer_lr=outer_lr,
        inner_steps=inner_steps,
        meta_batch_size=meta_batch_size,
        num_epochs=num_epochs,
    )

    train_maml_for_compression(
        models=models,
        corpus_dir=corpus_dir,
        output_dir=output_dir,
        maml_config=config,
        io_workers=io_workers,
        parallel_mode=parallel_mode,
        wandb_project=wandb_project,
        wandb_run_name=wandb_run_name,
        log_interval=log_interval,
    )


@app.command()
def eda(
    corpus_dir: Path = typer.Option(
        Path("./train-data"), "--corpus-dir", "-c", help="Directory with corpus files"
    ),
    output_dir: Path = typer.Option(
        Path("./eda_output"), "--output-dir", "-o", help="Output directory for analysis"
    ),
) -> None:
    """Run exploratory data analysis on training corpus."""
    from ml.eda_corpus import run_eda

    typer.echo("=" * 70)
    typer.echo("NEXUS-COMPRESS ML - Exploratory Data Analysis")
    typer.echo("=" * 70)

    try:
        df = run_eda(corpus_dir, output_dir)
        typer.echo(f"\n✅ Analysis complete! Generated files in {output_dir.resolve()}")
        typer.echo("\n📊 Summary:")
        typer.echo(f"   Total files: {len(df)}")
        typer.echo(f"   Total size: {df['file_size_mb'].sum():.2f} MB")
        typer.echo(f"   Mean entropy: {df['entropy'].mean():.4f} bits")
    except Exception as e:
        typer.echo(f"❌ Error during analysis: {e}", err=True)
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
