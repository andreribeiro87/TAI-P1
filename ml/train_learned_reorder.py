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
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

from ml.features import extract_features, features_to_vector
from ml.models import LearnedReorderMLP
from ml.sampler import (
    SKIP_TRAINING_ARTIFACT_SUFFIXES,
    CorpusEpochSampler,
    DocumentScope,
    corpus_file_is_candidate,
)

try:
    import tai_p1_py

    RUST_BINDINGS_AVAILABLE = True
except ImportError:
    RUST_BINDINGS_AVAILABLE = False
    print(
        "Warning: tai_p1_py not found. Install with: cd tai-p1-py && maturin develop --release"
    )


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
) -> tuple[np.ndarray, np.ndarray]:
    pairs = [(c, do_empirical) for c in data_chunks]
    if len(pairs) == 0:
        return np.zeros((0, 32), dtype=np.float32), np.zeros((0, 8), dtype=np.float32)
    nw = max(1, min(num_workers, len(pairs)))
    if nw <= 1:
        rows = [_policy_dataset_chunk_task(p) for p in pairs]
    else:
        chunksize = max(1, len(pairs) // (nw * 8))
        backend = _effective_dataset_parallel_mode(parallel_mode)
        if backend == "thread":
            with ThreadPoolExecutor(max_workers=nw) as ex:
                rows = list(
                    ex.map(_policy_dataset_chunk_task, pairs, chunksize=chunksize)
                )
        else:
            with ProcessPoolExecutor(max_workers=nw) as ex:
                rows = list(
                    ex.map(_policy_dataset_chunk_task, pairs, chunksize=chunksize)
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
    ):
        do_empirical = bool(use_empirical and RUST_BINDINGS_AVAILABLE)
        nw = (
            num_workers
            if num_workers is not None
            else _default_parallel_workers(len(data_chunks))
        )
        print(
            f"  Building policy dataset: {len(data_chunks)} chunks, "
            f"workers={max(1, min(nw, len(data_chunks)))}, "
            f"backend={_effective_dataset_parallel_mode(parallel_mode)}, "
            f"empirical_labels={do_empirical}"
        )
        feats, labs = _parallel_map_policy_rows(
            data_chunks, do_empirical, nw, parallel_mode
        )
        self.features = torch.tensor(feats, dtype=torch.float32)
        self.labels = torch.tensor(labs, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(
        self, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor]:  # ty:ignore[invalid-method-override]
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
        for fp in files:
            chunks.extend(read_one(fp))
        return chunks
    chunks = []
    with ThreadPoolExecutor(max_workers=iw) as ex:
        for part in ex.map(read_one, files):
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
        for fp in files:
            chunks.extend(read_one(fp))
        return chunks
    chunks = []
    with ThreadPoolExecutor(max_workers=iw) as ex:
        for part in ex.map(read_one, files):
            chunks.extend(part)
    return chunks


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
) -> None:
    if use_empirical and not RUST_BINDINGS_AVAILABLE:
        print("Error: Empirical training requires tai_p1_py. Install it first:")
        print(
            "  cd tai-p1-py && PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1 maturin develop --release"
        )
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

    model = LearnedReorderMLP(input_dim=32, hidden_dim=hidden_dim, num_actions=8)
    model.to(dev)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    pin_memory = dev.type == "cuda"

    print("Starting training...")
    if epoch_sampler is not None:
        for epoch in range(epochs):
            paths = epoch_sampler.sample_epoch(epoch)
            chunks = load_chunks_from_paths(paths, io_workers=io_workers)
            if not chunks:
                print(f"Epoch {epoch + 1}: no chunks >= 64 B, skipping.")
                continue
            print(
                f"Epoch {epoch + 1}/{epochs}: {len(paths)} document(s), "
                f"{len(chunks)} chunks (empirical={use_empirical})"
            )
            dataset = TransformPolicyDataset(
                chunks,
                use_empirical=use_empirical,
                num_workers=dataset_workers,
                parallel_mode=dataset_parallel,
            )
            dataloader = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=True,
                num_workers=0,
                pin_memory=pin_memory,
            )
            if len(dataloader) == 0:
                continue
            total_loss = 0.0
            for features, labels in dataloader:
                features = features.to(dev, non_blocking=pin_memory)
                labels = labels.to(dev, non_blocking=pin_memory)
                optimizer.zero_grad()
                outputs = model(features)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            avg_loss = total_loss / len(dataloader)
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch + 1}/{epochs}, Loss: {avg_loss:.4f}")
    else:
        print(f"Loading corpus from {corpus_dir} (flat scan)...")
        chunks = load_corpus_files(
            corpus_dir, max_files=max_files, io_workers=io_workers
        )
        print(f"Loaded {len(chunks)} data chunks")
        print(f"Creating dataset (empirical={use_empirical})...")
        dataset = TransformPolicyDataset(
            chunks,
            use_empirical=use_empirical,
            num_workers=dataset_workers,
            parallel_mode=dataset_parallel,
        )
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=pin_memory,
        )
        if len(dataloader) == 0:
            print("No training batches; aborting.")
            return
        for epoch in range(epochs):
            total_loss = 0.0
            for features, labels in dataloader:
                features = features.to(dev, non_blocking=pin_memory)
                labels = labels.to(dev, non_blocking=pin_memory)
                optimizer.zero_grad()
                outputs = model(features)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            avg_loss = total_loss / len(dataloader)
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch + 1}/{epochs}, Loss: {avg_loss:.4f}")

    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "learned_reorder.pt"
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, model_path)
    print(f"Model saved to {model_path}")

    weights = {
        "layer1_weight": model.layer1.weight.detach().cpu().numpy(),
        "layer1_bias": model.layer1.bias.detach().cpu().numpy(),
        "layer2_weight": model.layer2.weight.detach().cpu().numpy(),
        "layer2_bias": model.layer2.bias.detach().cpu().numpy(),
    }

    weights_path = output_dir / "learned_reorder_weights.npz"
    np.savez(weights_path, **weights)
    print(f"Weights saved to {weights_path}")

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
    }
    metadata_path = output_dir / "learned_reorder_metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Metadata saved to {metadata_path}")


def evaluate_model(model: nn.Module, test_chunks: list[bytes]) -> dict:
    from ml.features import features_to_vector

    model.eval()
    correct_predictions = 0
    total_original_entropy = 0.0
    total_transformed_entropy = 0.0
    total_best_entropy = 0.0

    with torch.no_grad():
        for chunk in test_chunks:
            features = extract_features(chunk)
            feature_vec = torch.tensor(
                features_to_vector(features), dtype=torch.float32
            ).unsqueeze(0)

            probs = model(feature_vec).squeeze()
            predicted_actions = (probs > 0.5).nonzero(as_tuple=True)[0].tolist()

            original_entropy = compute_entropy(chunk)
            best_actions = optimal_transforms_for_block_empirical(chunk)

            if predicted_actions:
                try:
                    predicted_entropy = evaluate_transform_chain(
                        chunk, tuple(predicted_actions)
                    )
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
    parser.add_argument(
        "--corpus-dir", type=Path, required=True, help="Path to corpus directory"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("./weights"), help="Output directory"
    )
    parser.add_argument(
        "--epochs", type=int, default=100, help="Number of training epochs"
    )
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument(
        "--learning-rate", type=float, default=1e-3, help="Learning rate"
    )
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

    args = parser.parse_args()
    scope = (
        DocumentScope.ALL_FILES
        if args.document_scope == "all_files"
        else DocumentScope.TOP_LEVEL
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
    )
