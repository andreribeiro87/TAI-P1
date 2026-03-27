"""Train the transform policy MLP for learned reorder.

This script trains a shallow MLP that selects which transforms to apply
based on block features. The model is trained empirically by actually
testing transform combinations using Rust implementations via PyO3 bindings.

Usage:
    # First, build and install the PyO3 module:
    cd tai-p1-py && PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1 maturin develop --release

    # Then run training (uses CUDA/MPS when --device auto and available; chunk
    # labeling parallelizes via threads on free-threaded Python or processes on GIL builds):
    python train_learned_reorder.py --corpus-dir ./corpora --output-dir ./weights
"""

import json
import os
import sys
import time
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, TensorDataset
from tqdm import tqdm

from ml.chunk_cache import ChunkCache
from ml.features import extract_features, features_to_vector
from ml.losses import get_loss
from ml.models import LearnedReorderMLP
from ml.sampler import (
    SKIP_TRAINING_ARTIFACT_SUFFIXES,
    CorpusEpochSampler,
    DocumentScope,
    corpus_file_is_candidate,
)

try:
    import wandb

    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

try:
    import tai_p1_py

    RUST_BINDINGS_AVAILABLE = True
except ImportError:
    RUST_BINDINGS_AVAILABLE = False
    print("Warning: tai_p1_py not found. Install with: cd tai-p1-py && maturin develop --release")


TRANSFORM_ACTIONS = {
    "bwt": 0,
    "mtf": 1,
    "rle": 2,
    "delta_first_order": 3,
    "delta_second_order": 4,
    "delta_xor": 5,
    "repair": 6,
    "bpe": 7,
}

ACTION_NAMES = list(TRANSFORM_ACTIONS.keys())

DEPENDENCY_ORDER = {
    "mtf": ["bwt"],
    "rle": ["mtf", "bwt"],
}


def _is_valid_chain(actions: list[int]) -> bool:
    action_set = set(actions)
    for action_idx in action_set:
        action_name = ACTION_NAMES[action_idx]
        deps = DEPENDENCY_ORDER.get(action_name, [])
        for dep in deps:
            if TRANSFORM_ACTIONS[dep] not in action_set:
                return False
    return True


def _generate_valid_chains(max_length: int = 4) -> list[tuple[int, ...]]:
    all_actions = list(range(len(TRANSFORM_ACTIONS)))
    valid_chains: list[tuple[int, ...]] = [()]

    for length in range(1, max_length + 1):
        for combo in combinations(all_actions, length):
            if _is_valid_chain(list(combo)):
                valid_chains.append(combo)

    return valid_chains


VALID_CHAINS = _generate_valid_chains(max_length=4)


def generate_model_name(
    loss: str,
    hidden_dim: int,
    learning_rate: float,
    epoch_sample_ratio: float,
    loss_gamma: float,
    loss_alpha: float,
    loss_clip: float,
    use_empirical: bool,
) -> str:
    parts = [
        "reorder",
        f"loss-{loss}",
        f"hdim-{hidden_dim}",
        f"lr-{learning_rate:g}".replace(".", "p"),
        f"esr-{epoch_sample_ratio}".replace(".", "p"),
        f"gamma-{loss_gamma}".replace(".", "p"),
        f"alpha-{loss_alpha}".replace(".", "p"),
        f"clip-{loss_clip}".replace(".", "p"),
        "empirical" if use_empirical else "heuristic",
    ]
    return "_".join(parts)


def compute_entropy(data: bytes) -> float:
    if not RUST_BINDINGS_AVAILABLE:
        if len(data) == 0:
            return 0.0
        hist = np.bincount(np.frombuffer(data, dtype=np.uint8), minlength=256)
        probs = hist / len(data)
        probs = probs[probs > 0]
        return -np.sum(probs * np.log2(probs))
    return tai_p1_py.compute_entropy(data)


def evaluate_transform_chain(data: bytes, actions: tuple[int, ...]) -> float:
    if not actions:
        return compute_entropy(data)

    if not RUST_BINDINGS_AVAILABLE:
        raise RuntimeError("Rust bindings not available")

    kind_map = {
        0: tai_p1_py.PyTransformKind.BwtM03,
        1: tai_p1_py.PyTransformKind.Mtf,
        2: tai_p1_py.PyTransformKind.Rle,
        3: tai_p1_py.PyTransformKind.DeltaFirstOrder,
        4: tai_p1_py.PyTransformKind.DeltaSecondOrder,
        5: tai_p1_py.PyTransformKind.DeltaXor,
        6: tai_p1_py.PyTransformKind.Repair,
        7: tai_p1_py.PyTransformKind.Bpe,
    }

    kinds = [kind_map[a] for a in actions]
    result = tai_p1_py.apply_transforms(data, kinds)
    return compute_entropy(bytes(result.data))


def optimal_transforms_for_block_empirical(data: bytes) -> list[int]:
    if not RUST_BINDINGS_AVAILABLE:
        raise RuntimeError("Rust bindings not available. Install tai_p1_py first.")

    best_actions: list[int] = []
    best_score = compute_entropy(data)

    for chain in VALID_CHAINS:
        if not chain:
            continue

        try:
            score = evaluate_transform_chain(data, chain)
            if score < best_score:
                best_score = score
                best_actions = list(chain)
        except Exception:
            continue

    return best_actions


def heuristic_transforms_for_block(data: bytes) -> list[int]:
    from ml.features import BlockType

    features = extract_features(data)
    actions = []

    if features["block_type"] == BlockType.TEXT:
        actions.append(TRANSFORM_ACTIONS["bwt"])
        actions.append(TRANSFORM_ACTIONS["mtf"])
        if features["run_density"] > 0.3:
            actions.append(TRANSFORM_ACTIONS["rle"])
        if features["entropy"] < 6.0:
            actions.append(TRANSFORM_ACTIONS["bpe"])

    elif features["block_type"] == BlockType.BINARY:
        if features["bwt_benefit_estimate"] > 0.3:
            actions.append(TRANSFORM_ACTIONS["bwt"])
            actions.append(TRANSFORM_ACTIONS["mtf"])
            if features["run_density"] > 0.4:
                actions.append(TRANSFORM_ACTIONS["rle"])
        if features["repetition_ratio"] > 0.3:
            actions.append(TRANSFORM_ACTIONS["repair"])

    elif features["block_type"] == BlockType.NUMERICAL:
        if features["run_density"] > 0.5 and features["zero_density"] < 0.3:
            actions.append(TRANSFORM_ACTIONS["delta_first_order"])
        actions.append(TRANSFORM_ACTIONS["bwt"])
        actions.append(TRANSFORM_ACTIONS["mtf"])

    elif features["block_type"] == BlockType.REPETITIVE:
        actions.append(TRANSFORM_ACTIONS["repair"])
        actions.append(TRANSFORM_ACTIONS["bwt"])
        actions.append(TRANSFORM_ACTIONS["mtf"])
        actions.append(TRANSFORM_ACTIONS["rle"])

    else:
        if features["bwt_benefit_estimate"] > 0.2:
            actions.append(TRANSFORM_ACTIONS["bwt"])
            actions.append(TRANSFORM_ACTIONS["mtf"])
        if features["run_density"] > 0.4:
            actions.append(TRANSFORM_ACTIONS["rle"])

    return actions


def resolve_training_device(kind: str = "auto") -> torch.device:
    k = kind.strip().lower()
    if k == "cpu":
        return torch.device("cpu")
    if k == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        print("Warning: --device cuda requested but CUDA is unavailable; using CPU.")
        return torch.device("cpu")
    if k == "mps":
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        print("Warning: --device mps requested but MPS is unavailable; using CPU.")
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _gil_enabled() -> bool:
    fn = getattr(sys, "_is_gil_enabled", None)
    if fn is None:
        return True
    return bool(fn())


def _effective_dataset_parallel_mode(mode: str) -> str:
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


def _policy_dataset_chunk_task(
    pair: tuple[bytes, bool],
) -> tuple[np.ndarray, np.ndarray]:
    chunk, do_empirical = pair
    vec = np.asarray(features_to_vector(extract_features(chunk)), dtype=np.float32)
    if do_empirical:
        actions = optimal_transforms_for_block_empirical(chunk)
    else:
        actions = heuristic_transforms_for_block(chunk)
    label = np.zeros(len(TRANSFORM_ACTIONS), dtype=np.float32)
    for a in actions:
        label[a] = 1.0
    return vec, label


def _parallel_map_policy_rows(
    data_chunks: list[bytes],
    do_empirical: bool,
    num_workers: int,
    parallel_mode: str,
    desc: str = "Computing labels",
) -> tuple[np.ndarray, np.ndarray]:
    pairs = [(c, do_empirical) for c in data_chunks]
    if len(pairs) == 0:
        return np.zeros((0, 32), dtype=np.float32), np.zeros((0, 8), dtype=np.float32)
    nw = max(1, min(num_workers, len(pairs)))
    if nw <= 1:
        rows = []
        for p in tqdm(pairs, desc=desc, unit="chunk"):
            rows.append(_policy_dataset_chunk_task(p))
    else:
        chunksize = max(1, len(pairs) // (nw * 8))
        backend = _effective_dataset_parallel_mode(parallel_mode)
        if backend == "thread":
            with ThreadPoolExecutor(max_workers=nw) as ex:
                rows = list(
                    tqdm(
                        ex.map(_policy_dataset_chunk_task, pairs, chunksize=chunksize),
                        total=len(pairs),
                        desc=desc,
                        unit="chunk",
                    )
                )
        else:
            with ProcessPoolExecutor(max_workers=nw) as ex:
                rows = list(
                    tqdm(
                        ex.map(_policy_dataset_chunk_task, pairs, chunksize=chunksize),
                        total=len(pairs),
                        desc=desc,
                        unit="chunk",
                    )
                )
    feats = np.stack([r[0] for r in rows], axis=0)
    labs = np.stack([r[1] for r in rows], axis=0)
    return feats, labs


class TransformPolicyDataset(Dataset):
    def __init__(
        self,
        data_chunks: list[bytes],
        use_empirical: bool = True,
        num_workers: int | None = None,
        parallel_mode: str = "auto",
        desc: str = "Building dataset",
    ):
        do_empirical = bool(use_empirical and RUST_BINDINGS_AVAILABLE)
        nw = num_workers if num_workers is not None else _default_parallel_workers(len(data_chunks))
        print(
            f"  Building policy dataset: {len(data_chunks)} chunks, "
            f"workers={max(1, min(nw, len(data_chunks)))}, "
            f"backend={_effective_dataset_parallel_mode(parallel_mode)}, "
            f"empirical_labels={do_empirical}"
        )
        feats, labs = _parallel_map_policy_rows(
            data_chunks, do_empirical, nw, parallel_mode, desc=desc
        )
        self.features = torch.tensor(feats, dtype=torch.float32)
        self.labels = torch.tensor(labs, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:  # ty:ignore[invalid-method-override]
        return self.features[idx], self.labels[idx]


def _iter_candidate_files_under_document(
    root: Path, skip_suffixes: frozenset[str]
) -> Iterator[Path]:
    if root.is_file():
        if corpus_file_is_candidate(root, skip_suffixes):
            yield root
        return
    if root.is_dir():
        for p in sorted(root.rglob("*")):
            if corpus_file_is_candidate(p, skip_suffixes):
                yield p


def _file_to_chunks(file_path: Path, block_size: int) -> list[bytes]:
    try:
        data = file_path.read_bytes()
    except OSError:
        return []
    out: list[bytes] = []
    for i in range(0, len(data), block_size):
        block = data[i : i + block_size]
        if len(block) >= 64:
            out.append(block)
    return out


def load_chunks_from_paths(
    document_paths: list[Path],
    block_size: int = 4096,
    skip_suffixes: frozenset[str] = SKIP_TRAINING_ARTIFACT_SUFFIXES,
    io_workers: int | None = None,
    desc: str = "Loading files",
) -> list[bytes]:
    files: list[Path] = []
    for doc in document_paths:
        files.extend(_iter_candidate_files_under_document(doc, skip_suffixes))
    if not files:
        return []
    if io_workers is not None:
        iw = max(1, min(io_workers, len(files)))
    else:
        iw = max(1, min(8, len(files), os.cpu_count() or 4))

    def read_one(p: Path) -> list[bytes]:
        return _file_to_chunks(p, block_size)

    if iw <= 1:
        chunks = []
        for fp in tqdm(files, desc=desc, unit="file"):
            chunks.extend(read_one(fp))
        return chunks
    chunks = []
    with ThreadPoolExecutor(max_workers=iw) as ex:
        for part in tqdm(ex.map(read_one, files), total=len(files), desc=desc, unit="file"):
            chunks.extend(part)
    return chunks


def load_corpus_files(
    corpus_dir: Path,
    block_size: int = 4096,
    max_files: int = 100,
    io_workers: int | None = None,
) -> list[bytes]:
    files: list[Path] = []
    file_count = 0
    for file_path in sorted(corpus_dir.rglob("*")):
        if corpus_file_is_candidate(file_path, SKIP_TRAINING_ARTIFACT_SUFFIXES):
            if file_count >= max_files:
                break
            files.append(file_path)
            file_count += 1
    if not files:
        return []
    if io_workers is not None:
        iw = max(1, min(io_workers, len(files)))
    else:
        iw = max(1, min(8, len(files), os.cpu_count() or 4))

    def read_one(p: Path) -> list[bytes]:
        return _file_to_chunks(p, block_size)

    if iw <= 1:
        chunks: list[bytes] = []
        for fp in tqdm(files, desc="Loading corpus files", unit="file"):
            chunks.extend(read_one(fp))
        return chunks
    chunks = []
    with ThreadPoolExecutor(max_workers=iw) as ex:
        for part in tqdm(
            ex.map(read_one, files), total=len(files), desc="Loading corpus files", unit="file"
        ):
            chunks.extend(part)
    return chunks


def split_train_val(
    features: np.ndarray,
    labels: np.ndarray,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split data into train/validation sets."""
    n = len(features)
    n_val = int(n * val_ratio)
    n_train = n - n_val

    rng = np.random.RandomState(seed)
    indices = rng.permutation(n)

    train_idx = indices[:n_train]
    val_idx = indices[n_train:]

    return (
        features[train_idx],
        labels[train_idx],
        features[val_idx],
        labels[val_idx],
    )


def evaluate_model_on_data(
    model: nn.Module,
    features: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device,
    criterion: nn.Module,
    batch_size: int = 256,
) -> dict:
    """Evaluate model on a dataset."""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        n_samples = len(features)
        n_batches = (n_samples + batch_size - 1) // batch_size

        for i in range(n_batches):
            start = i * batch_size
            end = min(start + batch_size, n_samples)
            batch_feats = features[start:end].to(device)
            batch_labels = labels[start:end].to(device)

            outputs = model(batch_feats)
            loss = criterion(outputs, batch_labels)
            total_loss += loss.item() * (end - start)

            # Binary accuracy (threshold 0.5)
            preds = (outputs > 0.5).float()
            correct = ((preds == batch_labels).all(dim=1)).sum().item()
            total_correct += correct
            total_samples += end - start

    avg_loss = total_loss / total_samples if total_samples > 0 else 0
    accuracy = total_correct / total_samples if total_samples > 0 else 0

    return {
        "loss": avg_loss,
        "accuracy": accuracy,
        "num_samples": total_samples,
    }


def train(
    corpus_dir: Path,
    output_dir: Path,
    epochs: int = 100,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    hidden_dim: int = 64,
    use_empirical: bool = True,
    max_files: int = 100,
    use_corpus_epoch_sampler: bool = True,
    min_per_type: int = 2,
    epoch_sample_size: int | None = None,
    sampler_seed: int | None = None,
    document_scope: DocumentScope = DocumentScope.TOP_LEVEL,
    device: str = "auto",
    dataset_workers: int | None = None,
    dataset_parallel: str = "auto",
    io_workers: int | None = None,
    cache_dir: Path = Path("./cache"),
    val_ratio: float = 0.1,
    wandb_project: str | None = None,
    wandb_run_name: str | None = None,
    log_interval: int = 1,
    max_docs: int | None = None,
    max_chunks: int | None = None,
    epoch_sample_ratio: float = 0.7,
    loss: str = "focal",
    loss_gamma: float = 2.0,
    loss_alpha: float = 0.25,
    loss_clip: float = 0.05,
    patience: int = 0,
    min_delta: float = 1e-4,
) -> None:
    """Train the transform policy MLP with caching and logging.

    Args:
        corpus_dir: Directory containing training corpus
        output_dir: Directory to save model weights
        epochs: Number of training epochs
        batch_size: Training batch size
        learning_rate: Learning rate for optimizer
        hidden_dim: Hidden layer dimension
        use_empirical: Use empirical transform evaluation (requires Rust bindings)
        max_files: Max files when not using epoch sampler
        use_corpus_epoch_sampler: Use per-epoch corpus sampling
        min_per_type: Minimum documents per BlockType each epoch
        epoch_sample_size: Max documents per epoch after min-per-type
        sampler_seed: RNG seed for sampling
        document_scope: Document discovery scope
        device: PyTorch device (auto/cuda/mps/cpu)
        dataset_workers: Workers for chunk labeling
        dataset_parallel: Parallel backend (auto/thread/process)
        io_workers: Workers for file reading
        cache_dir: Directory for caching preprocessed chunks
        val_ratio: Validation set ratio (0-1)
        wandb_project: W&B project name (None to disable)
        wandb_run_name: W&B run name
        log_interval: Log metrics every N epochs
        max_docs: Maximum number of documents to use (None = all). Applied after sampling.
        max_chunks: Maximum number of chunks to use for training (None = all). Applied after loading.
        epoch_sample_ratio: Fraction of cached training data to sample each epoch (0-1). Default 0.7.
        loss: Loss function to use. Options: 'bce', 'focal', 'asl', 'weighted_bce', 'dr', 'soft_focal'. Default 'focal'.
        loss_gamma: Gamma parameter for Focal/ASL losses (focusing strength). Default 2.0.
        loss_alpha: Alpha parameter for Focal loss (positive/negative balance). Default 0.25.
        loss_clip: Clip threshold for ASL negative samples. Default 0.05.
        patience: Early stopping patience in steps (0 = disabled). Default 0.
        min_delta: Minimum EMA improvement for early stopping. Default 1e-4.
    """
    output_dir = output_dir / "reorder"
    output_dir.mkdir(parents=True, exist_ok=True)
    if use_empirical and not RUST_BINDINGS_AVAILABLE:
        print("Error: Empirical training requires tai_p1_py. Install it first:")
        print("  cd tai-p1-py && PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1 maturin develop --release")
        return

    if dataset_workers is not None and dataset_workers <= 0:
        dataset_workers = None

    dev = resolve_training_device(device)
    print(f"PyTorch device: {dev}")
    if dev.type == "cuda" and torch.cuda.is_available():
        print(f"  CUDA: {torch.cuda.get_device_name(0)}")
    gil_note = "disabled" if not _gil_enabled() else "enabled"
    print(
        f"Python GIL: {gil_note} (dataset parallel default: {_effective_dataset_parallel_mode(dataset_parallel)})"
    )

    model_base_name = generate_model_name(
        loss,
        hidden_dim,
        learning_rate,
        epoch_sample_ratio,
        loss_gamma,
        loss_alpha,
        loss_clip,
        use_empirical,
    )

    # Initialize W&B if requested
    use_wandb = wandb_project is not None and WANDB_AVAILABLE
    if use_wandb:
        wandb.init(
            project=wandb_project,
            name=wandb_run_name if wandb_run_name is not None else model_base_name,
            config={
                "epochs": epochs,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
                "hidden_dim": hidden_dim,
                "use_empirical": use_empirical,
                "corpus_dir": str(corpus_dir),
                "val_ratio": val_ratio,
            },
        )
    elif wandb_project is not None and not WANDB_AVAILABLE:
        print("Warning: wandb requested but not installed. Skipping W&B logging.")

    # Initialize cache
    cache = ChunkCache(cache_dir=cache_dir)
    cache_exists = cache.exists(corpus_dir, 4096, use_empirical, SKIP_TRAINING_ARTIFACT_SUFFIXES)

    train_features: np.ndarray | None = None
    train_labels: np.ndarray | None = None
    val_features: np.ndarray | None = None
    val_labels: np.ndarray | None = None

    epoch_sampler: CorpusEpochSampler | None = None
    trained_with_epoch_sampler = False

    if use_corpus_epoch_sampler:
        try:
            epoch_sampler = CorpusEpochSampler(
                corpus_root=corpus_dir,
                min_per_type=min_per_type,
                sample_size=epoch_sample_size,
                seed=sampler_seed,
                scope=document_scope,
                skip_suffixes=SKIP_TRAINING_ARTIFACT_SUFFIXES,
            )
            print("Indexing corpus for epoch sampling...")
            epoch_sampler.index()
            trained_with_epoch_sampler = True
            print(
                f"CorpusEpochSampler: {len(epoch_sampler.document_paths)} documents, "
                f"min_per_type={min_per_type}, scope={document_scope.value}"
            )
        except ValueError as err:
            print(f"Warning: CorpusEpochSampler not used ({err})")
            print(f"Falling back to flat scan (max {max_files} files).")
            epoch_sampler = None

    # Try to load from cache first
    if cache_exists:
        print(f"\nLoading cached dataset...")
        loaded = cache.load(corpus_dir, 4096, use_empirical, SKIP_TRAINING_ARTIFACT_SUFFIXES)
        if loaded:
            chunks, all_features, all_labels = cache.get_data()
            print(f"  Loaded {len(chunks)} chunks from cache")

            # Apply max_chunks limit if specified (for cache, we subsample the loaded data)
            if max_chunks is not None and len(chunks) > max_chunks:
                print(f"  Limiting to {max_chunks} chunks (from {len(chunks)})")
                indices = np.random.RandomState(42).permutation(len(chunks))[:max_chunks]
                chunks = [chunks[i] for i in indices]
                all_features = all_features[indices]
                all_labels = all_labels[indices]

            # Split into train/val
            train_features, train_labels, val_features, val_labels = split_train_val(
                all_features, all_labels, val_ratio=val_ratio
            )
            print(f"  Train: {len(train_features)}, Val: {len(val_features)}")

    # Build dataset from scratch if not cached
    if train_features is None:
        print(f"\n{'=' * 70}")
        print("BUILDING DATASET (this will be cached for future epochs)")
        print(f"{'=' * 70}")

        if epoch_sampler is not None:
            # Sample first epoch to build cache
            paths = epoch_sampler.sample_epoch(0)
            # Apply max_docs limit if specified
            if max_docs is not None and len(paths) > max_docs:
                paths = paths[:max_docs]
                print(f"\nSampling epoch 0: {len(paths)} documents (limited to {max_docs})")
            else:
                print(f"\nSampling epoch 0: {len(paths)} documents")
            chunks = load_chunks_from_paths(
                paths, io_workers=io_workers, desc="Loading chunks (epoch 0)"
            )
        else:
            print(f"Loading corpus from {corpus_dir} (flat scan)...")
            # For flat scan, max_docs controls how many files to process
            effective_max_files = max_docs if max_docs is not None else max_files
            chunks = load_corpus_files(
                corpus_dir, max_files=effective_max_files, io_workers=io_workers
            )

        if not chunks:
            print("Error: No chunks loaded. Check corpus directory.")
            return

        # Apply max_chunks limit if specified (before expensive label computation)
        if max_chunks is not None and len(chunks) > max_chunks:
            print(f"\nLimiting to {max_chunks} chunks (from {len(chunks)})")
            rng = np.random.RandomState(42)
            selected_indices = rng.permutation(len(chunks))[:max_chunks]
            chunks = [chunks[i] for i in selected_indices]

        print(f"\nTotal chunks: {len(chunks)}")
        print(f"Creating dataset with empirical={use_empirical}...")

        # Build dataset with progress bar
        dataset = TransformPolicyDataset(
            chunks,
            use_empirical=use_empirical,
            num_workers=dataset_workers,
            parallel_mode=dataset_parallel,
            desc="Computing empirical labels",
        )

        # Convert to numpy for caching and splitting
        all_features = dataset.features.numpy()
        all_labels = dataset.labels.numpy()

        # Split train/val
        train_features, train_labels, val_features, val_labels = split_train_val(
            all_features, all_labels, val_ratio=val_ratio
        )
        print(f"  Train: {len(train_features)}, Val: {len(val_features)}")

        # Save to cache
        print(f"\nSaving to cache...")
        cache.initialize(
            corpus_dir=corpus_dir,
            block_size=4096,
            use_empirical=use_empirical,
            skip_suffixes=SKIP_TRAINING_ARTIFACT_SUFFIXES,
            chunks=chunks,
            features=all_features,
            labels=all_labels,
        )
        print(f"  Cache saved to: {cache._cache_path}")

    # Create tensor datasets
    train_dataset = TensorDataset(
        torch.tensor(train_features, dtype=torch.float32),
        torch.tensor(train_labels, dtype=torch.float32),
    )
    val_dataset = TensorDataset(
        torch.tensor(val_features, dtype=torch.float32),
        torch.tensor(val_labels, dtype=torch.float32),
    )

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=dev.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=0,
        pin_memory=dev.type == "cuda",
    )

    # Initialize model
    model = LearnedReorderMLP(input_dim=32, hidden_dim=hidden_dim, num_actions=8)
    model.to(dev)
    criterion = get_loss(
        loss,
        gamma=loss_gamma,
        alpha=loss_alpha,
        clip=loss_clip,
    )
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    print(f"Model name base: {model_base_name}")

    print(f"\n{'=' * 70}")
    print("STARTING TRAINING")
    print(f"{'=' * 70}")
    print(f"Model: LearnedReorderMLP ({sum(p.numel() for p in model.parameters())} params)")
    print(f"Loss: {loss} (gamma={loss_gamma}, alpha={loss_alpha}, clip={loss_clip})")
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")

    best_val_loss = float("inf")
    training_start_time = time.time()

    ema_loss: float | None = None
    ema_decay = 0.99
    best_ema = float("inf")
    steps_without_improvement = 0
    best_state_dict = None
    early_stopped = False
    global_step = 0

    if patience > 0:
        print(f"Early stopping: patience={patience} steps, min_delta={min_delta}")

    epoch_rng = np.random.RandomState(sampler_seed if sampler_seed is not None else 42)
    n_train = len(train_features)

    # Training loop with per-epoch sampling
    for epoch in range(epochs):
        if early_stopped:
            break
        epoch_start = time.time()

        # Sample a fresh subset of training data each epoch
        perm = epoch_rng.permutation(n_train)
        sample_size = max(1, int(n_train * epoch_sample_ratio))
        sampled_idx = perm[:sample_size]
        epoch_features = train_features[sampled_idx]
        epoch_labels = train_labels[sampled_idx]

        epoch_dataset = TensorDataset(
            torch.tensor(epoch_features, dtype=torch.float32),
            torch.tensor(epoch_labels, dtype=torch.float32),
        )
        epoch_loader = DataLoader(
            epoch_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=dev.type == "cuda",
        )

        model.train()
        train_loss = 0.0

        pbar = tqdm(
            epoch_loader,
            desc=f"Epoch {epoch + 1}/{epochs} ({sample_size} samples)",
            unit="batch",
            leave=False,
        )
        for features, labels in pbar:
            features = features.to(dev, non_blocking=dev.type == "cuda")
            labels = labels.to(dev, non_blocking=dev.type == "cuda")

            optimizer.zero_grad()
            outputs = model(features)
            loss_val = criterion(outputs, labels)
            loss_val.backward()
            optimizer.step()

            step_loss = loss_val.item()
            train_loss += step_loss
            global_step += 1

            ema_loss = (
                step_loss
                if ema_loss is None
                else ema_decay * ema_loss + (1 - ema_decay) * step_loss
            )

            if patience > 0:
                if ema_loss < best_ema - min_delta:
                    best_ema = ema_loss
                    steps_without_improvement = 0
                    best_state_dict = {
                        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                    }
                else:
                    steps_without_improvement += 1
                    if steps_without_improvement >= patience:
                        print(
                            f"\nEarly stopping at step {global_step} "
                            f"(no improvement for {patience} steps, best EMA={best_ema:.4f})"
                        )
                        early_stopped = True
                        break

            postfix = {"loss": f"{step_loss:.4f}"}
            if ema_loss is not None:
                postfix["ema"] = f"{ema_loss:.4f}"
            if patience > 0:
                postfix["wait"] = f"{steps_without_improvement}/{patience}"
            pbar.set_postfix(postfix)

        avg_train_loss = train_loss / len(epoch_loader)

        # Validation
        val_metrics = evaluate_model_on_data(
            model, val_dataset.tensors[0], val_dataset.tensors[1], dev, criterion, batch_size * 2
        )
        val_loss = val_metrics["loss"]
        val_acc = val_metrics["accuracy"]

        epoch_time = time.time() - epoch_start

        # Log to W&B
        if use_wandb:
            wandb.log(
                {
                    "epoch": epoch + 1,
                    "train_loss": avg_train_loss,
                    "val_loss": val_loss,
                    "val_accuracy": val_acc,
                    "epoch_time": epoch_time,
                    "learning_rate": optimizer.param_groups[0]["lr"],
                    "ema_loss": ema_loss,
                    "global_step": global_step,
                }
            )

        # Print progress
        if (epoch + 1) % log_interval == 0 or epoch == 0:
            print(
                f"Epoch {epoch + 1}/{epochs} | "
                f"train_loss: {avg_train_loss:.4f} | "
                f"val_loss: {val_loss:.4f} | "
                f"val_acc: {val_acc:.4f} | "
                f"time: {epoch_time:.1f}s"
            )

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_path = output_dir / f"{model_base_name}_best.pt"
            torch.save(
                {k: v.detach().cpu() for k, v in model.state_dict().items()},
                best_model_path,
            )

    total_time = time.time() - training_start_time
    print(f"\nTraining completed in {total_time / 60:.1f} minutes")

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)
        print(f"Restored best model (EMA loss={best_ema:.4f})")

    # Save final model
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / f"{model_base_name}.pt"
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, model_path)
    print(f"Model saved to {model_path}")

    # Save weights in numpy format for Rust
    weights = {
        "layer1_weight": model.layer1.weight.detach().cpu().numpy(),
        "layer1_bias": model.layer1.bias.detach().cpu().numpy(),
        "layer2_weight": model.layer2.weight.detach().cpu().numpy(),
        "layer2_bias": model.layer2.bias.detach().cpu().numpy(),
    }

    weights_path = output_dir / f"{model_base_name}_weights.npz"
    np.savez(weights_path, **weights)
    print(f"Weights saved to {weights_path}")

    # Final evaluation on validation set
    final_metrics = evaluate_model_on_data(
        model, val_dataset.tensors[0], val_dataset.tensors[1], dev, criterion, batch_size
    )
    print(f"\nFinal validation metrics:")
    print(f"  Loss: {final_metrics['loss']:.4f}")
    print(f"  Accuracy: {final_metrics['accuracy']:.4f}")

    # Metadata
    metadata = {
        "input_dim": 32,
        "hidden_dim": hidden_dim,
        "num_actions": 8,
        "action_names": ACTION_NAMES,
        "epochs": epochs,
        "use_empirical": use_empirical,
        "use_corpus_epoch_sampler": trained_with_epoch_sampler,
        "min_per_type": min_per_type,
        "epoch_sample_size": epoch_sample_size,
        "sampler_seed": sampler_seed,
        "document_scope": document_scope.value,
        "max_files_flat_fallback": max_files,
        "pytorch_device": str(dev),
        "device_request": device,
        "dataset_parallel": dataset_parallel,
        "dataset_workers": dataset_workers,
        "io_workers": io_workers,
        "gil_enabled": _gil_enabled(),
        "val_ratio": val_ratio,
        "final_val_loss": final_metrics["loss"],
        "final_val_accuracy": final_metrics["accuracy"],
        "best_val_loss": best_val_loss,
        "training_time_minutes": total_time / 60,
        "num_train_samples": len(train_features),
        "num_val_samples": len(val_features),
    }
    metadata_path = output_dir / "learned_reorder_metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Metadata saved to {metadata_path}")

    # Finish W&B run
    if use_wandb:
        wandb.finish()


def evaluate_model(model: nn.Module, test_chunks: list[bytes]) -> dict:
    from ml.features import features_to_vector

    model.eval()
    correct_predictions = 0
    total_original_entropy = 0.0
    total_transformed_entropy = 0.0
    total_best_entropy = 0.0

    with torch.no_grad():
        for chunk in tqdm(test_chunks, desc="Evaluating", unit="chunk"):
            features = extract_features(chunk)
            feature_vec = torch.tensor(features_to_vector(features), dtype=torch.float32).unsqueeze(
                0
            )

            probs = model(feature_vec).squeeze()
            predicted_actions = (probs > 0.5).nonzero(as_tuple=True)[0].tolist()

            original_entropy = compute_entropy(chunk)
            best_actions = optimal_transforms_for_block_empirical(chunk)

            if predicted_actions:
                try:
                    predicted_entropy = evaluate_transform_chain(chunk, tuple(predicted_actions))
                except Exception:
                    predicted_entropy = original_entropy
            else:
                predicted_entropy = original_entropy

            if best_actions:
                best_entropy = evaluate_transform_chain(chunk, tuple(best_actions))
            else:
                best_entropy = original_entropy

            total_original_entropy += original_entropy
            total_transformed_entropy += predicted_entropy
            total_best_entropy += best_entropy

            if set(predicted_actions) == set(best_actions):
                correct_predictions += 1

    n = len(test_chunks)
    return {
        "avg_original_entropy": total_original_entropy / n,
        "avg_predicted_entropy": total_transformed_entropy / n,
        "avg_best_entropy": total_best_entropy / n,
        "exact_match_accuracy": correct_predictions / n,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Train transform policy MLP with empirical evaluation"
    )
    parser.add_argument("--corpus-dir", type=Path, required=True, help="Path to corpus directory")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("./weights"), help="Output directory"
    )
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--hidden-dim", type=int, default=64, help="Hidden dimension")
    parser.add_argument(
        "--max-files",
        type=int,
        default=100,
        help="Maximum files when --no-epoch-sampler",
    )
    parser.add_argument(
        "--heuristic",
        action="store_true",
        help="Use heuristic labels instead of empirical",
    )
    parser.add_argument(
        "--no-epoch-sampler",
        action="store_true",
        help="Disable CorpusEpochSampler; flat rglob with --max-files",
    )
    parser.add_argument(
        "--min-per-type",
        type=int,
        default=2,
        help="Minimum documents per BlockType per epoch (CorpusEpochSampler)",
    )
    parser.add_argument(
        "--epoch-sample-size",
        type=int,
        default=None,
        help="Max documents per epoch after min-per-type (default: all)",
    )
    parser.add_argument(
        "--sampler-seed",
        type=int,
        default=None,
        help="Base RNG seed for CorpusEpochSampler",
    )
    parser.add_argument(
        "--document-scope",
        choices=("top_level", "all_files"),
        default="top_level",
        help="Corpus discovery scope for CorpusEpochSampler",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="PyTorch device: auto, cuda, mps, cpu",
    )
    parser.add_argument(
        "--dataset-workers",
        type=int,
        default=None,
        help="Workers for chunk labeling (default: min(32, CPUs); 1 = sequential)",
    )
    parser.add_argument(
        "--dataset-parallel",
        default="auto",
        help="auto, thread (good for free-threaded Python), or process",
    )
    parser.add_argument(
        "--io-workers",
        type=int,
        default=None,
        help="Threads for reading files into chunks (default: min(8, CPUs))",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("./cache"),
        help="Directory for caching preprocessed chunks",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.1,
        help="Validation set ratio (0-1)",
    )
    parser.add_argument(
        "--wandb-project",
        type=str,
        default=None,
        help="Weights & Biases project name (None to disable)",
    )
    parser.add_argument(
        "--wandb-run-name",
        type=str,
        default=None,
        help="Weights & Biases run name",
    )
    parser.add_argument(
        "--log-interval",
        type=int,
        default=1,
        help="Log metrics every N epochs",
    )
    parser.add_argument(
        "--max-docs",
        type=int,
        default=None,
        help="Maximum number of documents to use (limits dataset size)",
    )
    parser.add_argument(
        "--max-chunks",
        type=int,
        default=None,
        help="Maximum number of chunks to use for training",
    )
    parser.add_argument(
        "--epoch-sample-ratio",
        type=float,
        default=0.7,
        help="Fraction of cached training data to sample each epoch (0-1). Default 0.7.",
    )
    parser.add_argument(
        "--loss",
        type=str,
        default="focal",
        choices=["bce", "focal", "asl", "weighted_bce", "dr", "soft_focal"],
        help="Loss function: bce, focal (default), asl, weighted_bce, dr, soft_focal",
    )
    parser.add_argument(
        "--loss-gamma",
        type=float,
        default=2.0,
        help="Gamma parameter for Focal/ASL losses. Default 2.0.",
    )
    parser.add_argument(
        "--loss-alpha",
        type=float,
        default=0.25,
        help="Alpha parameter for Focal loss. Default 0.25.",
    )
    parser.add_argument(
        "--loss-clip",
        type=float,
        default=0.05,
        help="Clip threshold for ASL negative samples. Default 0.05.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=0,
        help="Early stopping patience in steps (0 = disabled)",
    )
    parser.add_argument(
        "--min-delta",
        type=float,
        default=1e-4,
        help="Minimum EMA improvement for early stopping",
    )

    args = parser.parse_args()
    scope = (
        DocumentScope.ALL_FILES if args.document_scope == "all_files" else DocumentScope.TOP_LEVEL
    )

    train(
        corpus_dir=args.corpus_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        hidden_dim=args.hidden_dim,
        use_empirical=not args.heuristic,
        max_files=args.max_files,
        use_corpus_epoch_sampler=not args.no_epoch_sampler,
        min_per_type=args.min_per_type,
        epoch_sample_size=args.epoch_sample_size,
        sampler_seed=args.sampler_seed,
        document_scope=scope,
        device=args.device,
        dataset_workers=args.dataset_workers,
        dataset_parallel=args.dataset_parallel,
        io_workers=args.io_workers,
        cache_dir=args.cache_dir,
        val_ratio=args.val_ratio,
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run_name,
        log_interval=args.log_interval,
        max_docs=args.max_docs,
        max_chunks=args.max_chunks,
        epoch_sample_ratio=args.epoch_sample_ratio,
        loss=args.loss,
        loss_gamma=args.loss_gamma,
        loss_alpha=args.loss_alpha,
        loss_clip=args.loss_clip,
        patience=args.patience,
        min_delta=args.min_delta,
    )
