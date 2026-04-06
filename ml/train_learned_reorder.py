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
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, TensorDataset
from tqdm import tqdm

from ml.chunk_cache import ChunkCache
from ml.features import extract_reorder_feature_vector
from ml.models import LearnedReorderMLP
from ml.sampler import (
    SKIP_TRAINING_ARTIFACT_SUFFIXES,
    GroupedDocumentPath,
    corpus_file_is_candidate,
)

if TYPE_CHECKING:
    from tai_p1_py import ModelEvaluationResult, PyModelKind, PyTransformKind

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
    "color_ycocg": 8,
    "row_predictor": 9,
    "byte_plane": 10,
    "stereo_mid_side": 11,
    "wavelet53": 12,
}

ACTION_NAMES = list(TRANSFORM_ACTIONS.keys())

EMPIRICAL_REFERENCE_MODELS = (
    "Order0Adaptive",
    "Order1",
    "FenwickOrder1",
    "PpmLite",
)

TEXT_CHAIN_RECIPES: list[tuple[str, ...]] = [
    (),  # 0: identity
    ("bwt", "mtf"),  # 1: BWT → MTF
    ("bwt", "mtf", "rle"),  # 2: BWT → MTF → RLE
    ("delta_first_order",),  # 3: delta 1st
    ("delta_first_order", "bwt", "mtf"),  # 4: delta 1st → BWT → MTF
    ("delta_first_order", "bwt", "mtf", "rle"),  # 5: delta 1st → BWT → MTF → RLE
    ("delta_xor",),  # 6: delta XOR
    ("delta_xor", "bwt", "mtf"),  # 7: delta XOR → BWT → MTF
    ("delta_xor", "bwt", "mtf", "rle"),  # 8: delta XOR → BWT → MTF → RLE
    ("delta_second_order",),  # 9: delta 2nd
    ("delta_second_order", "bwt", "mtf"),  # 10: delta 2nd → BWT → MTF
    ("delta_second_order", "bwt", "mtf", "rle"),  # 11: delta 2nd → BWT → MTF → RLE
    ("repair",),  # 12: Re-Pair
    ("repair", "bwt", "mtf"),  # 13: Re-Pair → BWT → MTF
    ("repair", "bwt", "mtf", "rle"),  # 14: Re-Pair → BWT → MTF → RLE
    ("bpe",),  # 15: BPE
    ("bpe", "bwt", "mtf"),  # 16: BPE → BWT → MTF
    ("bpe", "bwt", "mtf", "rle"),  # 17: BPE → BWT → MTF → RLE
    ("repair", "delta_first_order", "bwt", "mtf", "rle"),  # 18: repair → delta → BWT (5)
    ("bpe", "delta_first_order", "bwt", "mtf", "rle"),  # 19: BPE → delta → BWT (5)
    ("repair", "delta_xor", "bwt", "mtf", "rle"),  # 20: repair → delta XOR → BWT (5)
    ("bpe", "repair", "bwt", "mtf", "rle"),  # 21: BPE → repair → BWT (5)
    (
        "bpe",
        "repair",
        "delta_first_order",
        "bwt",
        "mtf",
        "rle",
    ),  # 22: BPE → repair → delta → BWT (6)
    ("bpe", "repair", "delta_xor", "bwt", "mtf", "rle"),  # 23: BPE → repair → delta XOR → BWT (6)
]

IMAGE_CHAIN_RECIPES: list[tuple[str, ...]] = [
    (),  # 0: identity
    ("row_predictor",),  # 1: row predictor
    ("row_predictor", "byte_plane"),  # 2: row → byte_plane
    ("row_predictor", "bwt", "mtf"),  # 3: row → BWT → MTF
    ("row_predictor", "bwt", "mtf", "rle"),  # 4: row → BWT → MTF → RLE
    ("row_predictor", "byte_plane", "bwt", "mtf"),  # 5: row → bp → BWT → MTF
    ("row_predictor", "byte_plane", "bwt", "mtf", "rle"),  # 6: row → bp → BWT → MTF → RLE (5)
    ("color_ycocg", "row_predictor"),  # 7: color → row
    ("color_ycocg", "row_predictor", "byte_plane"),  # 8: color → row → byte_plane
    ("color_ycocg", "row_predictor", "bwt", "mtf"),  # 9: color → row → BWT → MTF
    ("color_ycocg", "row_predictor", "bwt", "mtf", "rle"),  # 10: color → row → BWT → MTF → RLE (5)
    (
        "color_ycocg",
        "row_predictor",
        "byte_plane",
        "bwt",
        "mtf",
    ),  # 11: color → row → bp → BWT → MTF (5)
    (
        "color_ycocg",
        "row_predictor",
        "byte_plane",
        "bwt",
        "mtf",
        "rle",
    ),  # 12: color → row → bp → BWT → MTF → RLE (6)
    ("byte_plane",),  # 13: byte_plane
    ("byte_plane", "bwt", "mtf"),  # 14: bp → BWT → MTF
    ("byte_plane", "bwt", "mtf", "rle"),  # 15: bp → BWT → MTF → RLE
    ("wavelet53",),  # 16: wavelet
    ("wavelet53", "byte_plane"),  # 17: wavelet → byte_plane
    ("wavelet53", "bwt", "mtf"),  # 18: wavelet → BWT → MTF
    ("wavelet53", "bwt", "mtf", "rle"),  # 19: wavelet → BWT → MTF → RLE
    ("wavelet53", "byte_plane", "bwt", "mtf"),  # 20: wavelet → bp → BWT → MTF
    ("wavelet53", "byte_plane", "bwt", "mtf", "rle"),  # 21: wavelet → bp → BWT → MTF → RLE (5)
    ("color_ycocg", "wavelet53", "byte_plane"),  # 22: color → wavelet → byte_plane
    ("color_ycocg", "wavelet53", "bwt", "mtf"),  # 23: color → wavelet → BWT → MTF
    ("color_ycocg", "wavelet53", "bwt", "mtf", "rle"),  # 24: color → wavelet → BWT → MTF → RLE (5)
    (
        "color_ycocg",
        "wavelet53",
        "byte_plane",
        "bwt",
        "mtf",
    ),  # 25: color → wavelet → bp → BWT → MTF (5)
    (
        "color_ycocg",
        "wavelet53",
        "byte_plane",
        "bwt",
        "mtf",
        "rle",
    ),  # 26: color → wavelet → bp → BWT → MTF → RLE (6)
    ("delta_first_order",),  # 27: delta
    ("delta_first_order", "byte_plane"),  # 28: delta → byte_plane
    ("delta_first_order", "bwt", "mtf"),  # 29: delta → BWT → MTF
    ("delta_first_order", "bwt", "mtf", "rle"),  # 30: delta → BWT → MTF → RLE
    (
        "delta_first_order",
        "byte_plane",
        "bwt",
        "mtf",
        "rle",
    ),  # 31: delta → bp → BWT → MTF → RLE (5)
    (
        "color_ycocg",
        "row_predictor",
        "delta_first_order",
        "byte_plane",
        "bwt",
        "mtf",
        "rle",
    ),  # 32: full pipeline (7)
]

CHAIN_RECIPES = TEXT_CHAIN_RECIPES

DEPENDENCY_ORDER = {
    "mtf": ["bwt"],
    "rle": ["mtf", "bwt"],
}


def _is_valid_chain(actions: list[int]) -> bool:
    for action_idx in actions:
        action_name = ACTION_NAMES[action_idx]
        deps = DEPENDENCY_ORDER.get(action_name, [])
        for dep in deps:
            if TRANSFORM_ACTIONS[dep] not in actions:
                return False
    return True


def _build_valid_chains(recipes: list[tuple[str, ...]]) -> list[tuple[int, ...]]:
    return [tuple(TRANSFORM_ACTIONS[name] for name in recipe) for recipe in recipes]


def _build_chain_names(recipes: list[tuple[str, ...]]) -> list[str]:
    return ["identity" if not recipe else " -> ".join(recipe) for recipe in recipes]


VALID_CHAINS = _build_valid_chains(CHAIN_RECIPES)
CHAIN_NAMES = _build_chain_names(CHAIN_RECIPES)

TEXT_VALID_CHAINS = _build_valid_chains(TEXT_CHAIN_RECIPES)
TEXT_CHAIN_NAMES = _build_chain_names(TEXT_CHAIN_RECIPES)

IMAGE_VALID_CHAINS = _build_valid_chains(IMAGE_CHAIN_RECIPES)
IMAGE_CHAIN_NAMES = _build_chain_names(IMAGE_CHAIN_RECIPES)


def generate_model_name(
    hidden_dim: int,
    learning_rate: float,
    epoch_sample_ratio: float,
    domain: str = "text",
) -> str:
    parts = [
        "reorder",
        f"domain-{domain}",
        "arch-gated_residual",
        f"hdim-{hidden_dim}",
        f"lr-{learning_rate:g}".replace(".", "p"),
        f"esr-{epoch_sample_ratio}".replace(".", "p"),
        "chaincls",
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


def _transform_kind_map() -> dict[int, "PyTransformKind"]:
    return {
        TRANSFORM_ACTIONS["bwt"]: cast("PyTransformKind", tai_p1_py.PyTransformKind.BwtM03),
        TRANSFORM_ACTIONS["mtf"]: cast("PyTransformKind", tai_p1_py.PyTransformKind.Mtf),
        TRANSFORM_ACTIONS["rle"]: cast("PyTransformKind", tai_p1_py.PyTransformKind.Rle),
        TRANSFORM_ACTIONS["delta_first_order"]: cast(
            "PyTransformKind", tai_p1_py.PyTransformKind.DeltaFirstOrder
        ),
        TRANSFORM_ACTIONS["delta_second_order"]: cast(
            "PyTransformKind", tai_p1_py.PyTransformKind.DeltaSecondOrder
        ),
        TRANSFORM_ACTIONS["delta_xor"]: cast("PyTransformKind", tai_p1_py.PyTransformKind.DeltaXor),
        TRANSFORM_ACTIONS["repair"]: cast("PyTransformKind", tai_p1_py.PyTransformKind.Repair),
        TRANSFORM_ACTIONS["bpe"]: cast("PyTransformKind", tai_p1_py.PyTransformKind.Bpe),
        TRANSFORM_ACTIONS["color_ycocg"]: cast(
            "PyTransformKind", tai_p1_py.PyTransformKind.ColorYCoCg
        ),
        TRANSFORM_ACTIONS["row_predictor"]: cast(
            "PyTransformKind", tai_p1_py.PyTransformKind.RowPredictor
        ),
        TRANSFORM_ACTIONS["byte_plane"]: cast(
            "PyTransformKind", tai_p1_py.PyTransformKind.BytePlane
        ),
        TRANSFORM_ACTIONS["stereo_mid_side"]: cast(
            "PyTransformKind", tai_p1_py.PyTransformKind.StereoMidSide
        ),
        TRANSFORM_ACTIONS["wavelet53"]: cast(
            "PyTransformKind", tai_p1_py.PyTransformKind.Wavelet53
        ),
    }


def _reference_model_kinds() -> list["PyModelKind"]:
    return [
        cast("PyModelKind", getattr(tai_p1_py.PyModelKind, name))
        for name in EMPIRICAL_REFERENCE_MODELS
    ]


def _chain_cost(results: list["ModelEvaluationResult"]) -> float:
    valid_scores = [
        float(result.bits_per_byte)
        for result in results
        if result.lossless and result.error is None
    ]
    if not valid_scores:
        return float("inf")
    return min(valid_scores)


def evaluate_transform_chain(data: bytes, actions: tuple[int, ...]) -> float:
    if not RUST_BINDINGS_AVAILABLE:
        if not actions:
            return compute_entropy(data)
        raise RuntimeError("Rust bindings not available")

    kind_map = _transform_kind_map()
    kinds = [kind_map[a] for a in actions]
    results = tai_p1_py.evaluate_models(data, _reference_model_kinds(), kinds, True)
    return _chain_cost(results)


def optimal_transforms_for_block_empirical(
    data: bytes,
    valid_chains: list[tuple[int, ...]] | None = None,
) -> list[int]:
    if not RUST_BINDINGS_AVAILABLE:
        raise RuntimeError("Rust bindings not available. Install tai_p1_py first.")

    chains = valid_chains if valid_chains is not None else VALID_CHAINS
    best_actions: list[int] = []
    best_score = evaluate_transform_chain(data, ())

    for chain in chains:
        try:
            score = evaluate_transform_chain(data, chain)
            if score < best_score:
                best_score = score
                best_actions = list(chain)
        except Exception:
            continue

    return best_actions


def optimal_chain_index_for_block_empirical(
    data: bytes,
    valid_chains: list[tuple[int, ...]] | None = None,
) -> int:
    if not RUST_BINDINGS_AVAILABLE:
        raise RuntimeError("Rust bindings not available. Install tai_p1_py first.")

    chains = valid_chains if valid_chains is not None else VALID_CHAINS
    best_index = 0
    best_score = evaluate_transform_chain(data, chains[0])

    for chain_index, chain in enumerate(chains[1:], start=1):
        try:
            score = evaluate_transform_chain(data, chain)
            if score < best_score:
                best_score = score
                best_index = chain_index
        except Exception:
            continue

    return best_index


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


_ACTIVE_VALID_CHAINS: list[tuple[int, ...]] | None = None


def _policy_dataset_chunk_task(chunk: bytes) -> tuple[np.ndarray, np.int64]:
    vec = np.asarray(extract_reorder_feature_vector(chunk), dtype=np.float32)
    chain_index = optimal_chain_index_for_block_empirical(chunk, _ACTIVE_VALID_CHAINS)
    return vec, np.int64(chain_index)


def _parallel_map_policy_rows(
    data_chunks: list[bytes],
    num_workers: int,
    parallel_mode: str,
    desc: str = "Computing labels",
    valid_chains: list[tuple[int, ...]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    global _ACTIVE_VALID_CHAINS
    _ACTIVE_VALID_CHAINS = valid_chains
    if len(data_chunks) == 0:
        return np.zeros((0, 32), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    nw = max(1, min(num_workers, len(data_chunks)))
    if nw <= 1:
        rows = []
        for chunk in tqdm(data_chunks, desc=desc, unit="chunk"):
            rows.append(_policy_dataset_chunk_task(chunk))
    else:
        chunksize = max(1, len(data_chunks) // (nw * 8))
        backend = _effective_dataset_parallel_mode(parallel_mode)
        if backend == "thread":
            with ThreadPoolExecutor(max_workers=nw) as ex:
                rows = list(
                    tqdm(
                        ex.map(_policy_dataset_chunk_task, data_chunks, chunksize=chunksize),
                        total=len(data_chunks),
                        desc=desc,
                        unit="chunk",
                    )
                )
        else:
            with ProcessPoolExecutor(max_workers=nw) as ex:
                rows = list(
                    tqdm(
                        ex.map(_policy_dataset_chunk_task, data_chunks, chunksize=chunksize),
                        total=len(data_chunks),
                        desc=desc,
                        unit="chunk",
                    )
                )
    feats = np.stack([r[0] for r in rows], axis=0)
    labs = np.asarray([r[1] for r in rows], dtype=np.int64)
    return feats, labs


class TransformPolicyDataset(Dataset):
    def __init__(
        self,
        data_chunks: list[bytes],
        num_workers: int | None = None,
        parallel_mode: str = "auto",
        desc: str = "Building dataset",
        valid_chains: list[tuple[int, ...]] | None = None,
    ):
        nw = num_workers if num_workers is not None else _default_parallel_workers(len(data_chunks))
        print(
            f"  Building policy dataset: {len(data_chunks)} chunks, "
            f"workers={max(1, min(nw, len(data_chunks)))}, "
            f"backend={_effective_dataset_parallel_mode(parallel_mode)}, "
            "empirical_labels=True"
        )
        feats, labs = _parallel_map_policy_rows(
            data_chunks,
            nw,
            parallel_mode,
            desc=desc,
            valid_chains=valid_chains,
        )
        self.features = torch.tensor(feats, dtype=torch.float32)
        self.labels = torch.tensor(labs, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:  # ty:ignore[invalid-method-override]
        return self.features[idx], self.labels[idx]


def resolve_image_corpus_dir(corpus_dir: Path) -> Path:
    image_root = corpus_dir / "images"
    return image_root if image_root.is_dir() else corpus_dir


def collect_corpus_files(
    corpus_dir: Path,
    skip_suffixes: frozenset[str] = SKIP_TRAINING_ARTIFACT_SUFFIXES,
) -> list[Path]:
    """Collect all candidate corpus files recursively under corpus_dir."""
    return [p for p in sorted(corpus_dir.rglob("*")) if corpus_file_is_candidate(p, skip_suffixes)]


def load_grouped_chunks_from_paths(
    document_paths: list[GroupedDocumentPath],
    block_size: int = 4096,
    io_workers: int | None = None,
    desc: str = "Loading files",
) -> tuple[list[bytes], np.ndarray, list[str]]:
    if not document_paths:
        return [], np.zeros((0,), dtype=np.int32), []

    group_names = sorted({doc.group for doc in document_paths})
    group_to_index = {name: idx for idx, name in enumerate(group_names)}
    files = [(doc.path, group_to_index[doc.group]) for doc in document_paths]

    if io_workers is not None:
        iw = max(1, min(io_workers, len(files)))
    else:
        iw = max(1, min(8, len(files), os.cpu_count() or 4))

    def read_one(item: tuple[Path, int]) -> tuple[list[bytes], list[int]]:
        path, group_index = item
        chunks = _file_to_chunks(path, block_size)
        return chunks, [group_index] * len(chunks)

    chunks: list[bytes] = []
    group_ids: list[int] = []
    if iw <= 1:
        for item in tqdm(files, desc=desc, unit="file"):
            file_chunks, file_group_ids = read_one(item)
            chunks.extend(file_chunks)
            group_ids.extend(file_group_ids)
    else:
        with ThreadPoolExecutor(max_workers=iw) as ex:
            for file_chunks, file_group_ids in tqdm(
                ex.map(read_one, files), total=len(files), desc=desc, unit="file"
            ):
                chunks.extend(file_chunks)
                group_ids.extend(file_group_ids)

    return chunks, np.asarray(group_ids, dtype=np.int32), group_names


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


_IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif"})


def _file_to_chunks(file_path: Path, block_size: int) -> list[bytes]:
    try:
        if file_path.suffix.lower() in _IMAGE_SUFFIXES:
            try:
                from PIL import Image  # type: ignore[import-untyped]

                img = Image.open(file_path).convert("RGB")
                data: bytes = img.tobytes()
            except Exception:
                data = file_path.read_bytes()
        else:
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
    group_ids: np.ndarray,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split data into train/validation sets while preserving source and label coverage."""
    train_idx, val_idx = split_train_val_indices(labels, group_ids, val_ratio=val_ratio, seed=seed)

    return (
        features[train_idx],
        labels[train_idx],
        group_ids[train_idx],
        features[val_idx],
        labels[val_idx],
        group_ids[val_idx],
    )


def split_train_val_indices(
    labels: np.ndarray,
    group_ids: np.ndarray,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Return train/validation indices while preserving source and label coverage."""
    rng = np.random.RandomState(seed)
    train_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []

    for group_id in np.unique(group_ids):
        group_indices = np.flatnonzero(group_ids == group_id)
        group_labels = labels[group_indices]
        for label in np.unique(group_labels):
            label_indices = group_indices[group_labels == label]
            shuffled = rng.permutation(label_indices)
            if len(shuffled) <= 1 or val_ratio <= 0.0:
                train_parts.append(shuffled)
                continue
            n_val = int(round(len(shuffled) * val_ratio))
            n_val = max(1, min(len(shuffled) - 1, n_val))
            val_parts.append(shuffled[:n_val])
            train_parts.append(shuffled[n_val:])

    train_idx = np.concatenate(train_parts) if train_parts else np.zeros((0,), dtype=np.int64)
    val_idx = np.concatenate(val_parts) if val_parts else np.zeros((0,), dtype=np.int64)
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)

    return train_idx, val_idx


def sample_balanced_indices(
    group_ids: np.ndarray,
    sample_size: int,
    rng: np.random.RandomState,
) -> np.ndarray:
    unique_groups = np.unique(group_ids)
    if sample_size < len(unique_groups):
        raise ValueError(
            f"sample_size={sample_size} is smaller than number of groups {len(unique_groups)}"
        )

    base, remainder = divmod(sample_size, len(unique_groups))
    sampled_parts: list[np.ndarray] = []
    for group_offset, group_id in enumerate(unique_groups):
        group_pool = np.flatnonzero(group_ids == group_id)
        group_count = base + (1 if group_offset < remainder else 0)
        replace = group_count > len(group_pool)
        picked = rng.choice(group_pool, size=group_count, replace=replace)
        sampled_parts.append(np.asarray(picked, dtype=np.int64))

    sampled_idx = np.concatenate(sampled_parts)
    rng.shuffle(sampled_idx)
    return sampled_idx


def _label_distribution(labels: np.ndarray, chain_names: list[str]) -> dict[str, int]:
    counts = np.bincount(labels, minlength=len(chain_names))
    return {chain_names[idx]: int(counts[idx]) for idx in np.flatnonzero(counts)}


def _present_class_weights(
    labels: np.ndarray, num_classes: int, weight_cap: float = 3.0
) -> tuple[np.ndarray, int]:
    counts = np.bincount(labels, minlength=num_classes).astype(np.float32)
    present = counts > 0
    weights = np.zeros(num_classes, dtype=np.float32)
    if present.any():
        present_weights = counts[present].sum() / np.maximum(counts[present], 1.0)
        present_weights /= present_weights.mean()
        present_weights = np.clip(present_weights, None, weight_cap)
        weights[present] = present_weights
    return weights, int(present.sum())


def _calibrate_temperature(
    model: nn.Module,
    val_features: torch.Tensor,
    val_labels: torch.Tensor,
    device: torch.device,
    logit_mask: torch.Tensor | None,
) -> float:
    """Post-hoc temperature scaling: learn a scalar T that minimises NLL on the val set.

    Dividing logits by T > 1 softens overconfident predictions; T < 1 sharpens
    underconfident ones. The temperature does not affect argmax (Rust inference) but
    improves calibration of the confidence scores shown by the Python inference command.
    """
    model.eval()
    with torch.no_grad():
        logits = model(val_features.to(device))
        if logit_mask is not None:
            logits = logits + logit_mask
    logits = logits.detach()
    labels = val_labels.to(device)

    temperature = nn.Parameter(torch.ones(1, device=device))
    optim_t = torch.optim.LBFGS([temperature], lr=0.5, max_iter=100, line_search_fn="strong_wolfe")

    def _step() -> torch.Tensor:
        optim_t.zero_grad()
        loss = F.cross_entropy(logits / temperature.clamp(min=1e-3), labels)
        loss.backward()
        return loss

    optim_t.step(_step)
    return float(temperature.clamp(min=1e-3).item())


def evaluate_model_on_data(
    model: nn.Module,
    features: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device,
    criterion: nn.Module,
    batch_size: int = 256,
    num_classes: int | None = None,
    chain_names: list[str] | None = None,
    logit_mask: torch.Tensor | None = None,
) -> dict:
    model.eval()
    _chain_names = chain_names if chain_names is not None else CHAIN_NAMES
    _num_classes = num_classes if num_classes is not None else len(_chain_names)
    weighted_loss_sum = 0.0
    ce_loss_sum = 0.0
    total_correct = 0
    total_samples = 0
    total_entropy = 0.0
    confusion_matrix = np.zeros((_num_classes, _num_classes), dtype=np.int64)
    class_weights = getattr(criterion, "weight", None)
    label_smoothing = float(getattr(criterion, "label_smoothing", 0.0))

    with torch.no_grad():
        n_samples = len(features)
        n_batches = (n_samples + batch_size - 1) // batch_size

        for i in range(n_batches):
            start = i * batch_size
            end = min(start + batch_size, n_samples)
            batch_feats = features[start:end].to(device)
            batch_labels = labels[start:end].to(device)

            outputs = model(batch_feats)
            if logit_mask is not None:
                outputs = outputs + logit_mask
            weighted_per_sample = F.cross_entropy(
                outputs,
                batch_labels,
                reduction="none",
                weight=class_weights,
                label_smoothing=label_smoothing,
            )
            ce_per_sample = F.cross_entropy(
                outputs,
                batch_labels,
                reduction="none",
                label_smoothing=label_smoothing,
            )
            weighted_loss_sum += weighted_per_sample.sum().item()
            ce_loss_sum += ce_per_sample.sum().item()

            probs = F.softmax(outputs, dim=-1)
            log_probs = torch.log(probs + 1e-10)
            batch_entropy = -(probs * log_probs).sum(dim=-1).mean().item()
            total_entropy += batch_entropy * (end - start)

            preds = outputs.argmax(dim=1)
            correct = (preds == batch_labels).sum().item()
            total_correct += correct
            total_samples += end - start

            batch_true = batch_labels.detach().cpu().numpy()
            batch_pred = preds.detach().cpu().numpy()
            np.add.at(confusion_matrix, (batch_true, batch_pred), 1)

    avg_weighted_loss = weighted_loss_sum / total_samples if total_samples > 0 else 0.0
    avg_ce_loss = ce_loss_sum / total_samples if total_samples > 0 else 0.0
    accuracy = total_correct / total_samples if total_samples > 0 else 0
    avg_entropy = total_entropy / total_samples if total_samples > 0 else 0.0

    per_class_stats = []
    macro_precision_sum = 0.0
    macro_recall_sum = 0.0
    macro_f1_sum = 0.0
    num_present_classes = 0

    for idx in range(_num_classes):
        name = _chain_names[idx] if idx < len(_chain_names) else f"chain_{idx}"
        support = int(confusion_matrix[idx].sum())
        tp = int(confusion_matrix[idx, idx])
        predicted_as_idx = int(confusion_matrix[:, idx].sum())

        recall = tp / support if support > 0 else 0.0
        precision = tp / predicted_as_idx if predicted_as_idx > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        per_class_stats.append(
            {
                "index": idx,
                "chain": name,
                "support": support,
                "correct": tp,
                "recall": recall,
                "precision": precision,
                "f1": f1,
            }
        )

        if support > 0:
            macro_precision_sum += precision
            macro_recall_sum += recall
            macro_f1_sum += f1
            num_present_classes += 1

    macro_precision = macro_precision_sum / num_present_classes if num_present_classes > 0 else 0.0
    macro_recall = macro_recall_sum / num_present_classes if num_present_classes > 0 else 0.0
    macro_f1 = macro_f1_sum / num_present_classes if num_present_classes > 0 else 0.0

    return {
        "loss": avg_weighted_loss,
        "weighted_loss": avg_weighted_loss,
        "ce_loss": avg_ce_loss,
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "prediction_entropy": avg_entropy,
        "num_samples": total_samples,
        "confusion_matrix": confusion_matrix,
        "per_class_stats": per_class_stats,
    }


def train(
    corpus_dir: Path,
    output_dir: Path,
    epochs: int = 100,
    batch_size: int = 512,
    learning_rate: float = 1e-3,
    hidden_dim: int = 96,
    sampler_seed: int | None = None,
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
    label_smoothing: float = 0.05,
    patience: int = 0,
    min_delta: float = 1e-4,
    domain: str = "text",
    weight_cap: float = 3.0,
) -> None:
    """Train the image transform policy MLP with empirical chain labels.

    Args:
        corpus_dir: Directory containing training corpus
        output_dir: Directory to save model weights
        epochs: Number of training epochs
        batch_size: Training batch size
        learning_rate: Learning rate for optimizer
        hidden_dim: Hidden layer dimension
        sampler_seed: RNG seed for sampling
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
        label_smoothing: Label smoothing for cross-entropy training.
        patience: Early stopping patience in steps (0 = disabled). Default 0.
        min_delta: Minimum EMA improvement for early stopping. Default 1e-4.
        domain: Training domain: 'text' for text/binary, 'image' for image transforms.
        weight_cap: Maximum per-class weight multiplier. Clips inverse-frequency weights so
            rare classes never dominate more than this factor above the mean. Default 3.0.
    """
    if domain == "image":
        active_chain_recipes = IMAGE_CHAIN_RECIPES
        active_valid_chains = IMAGE_VALID_CHAINS
        active_chain_names = IMAGE_CHAIN_NAMES
    else:
        active_chain_recipes = TEXT_CHAIN_RECIPES
        active_valid_chains = TEXT_VALID_CHAINS
        active_chain_names = TEXT_CHAIN_NAMES

    num_chains = len(active_chain_recipes)

    output_dir = output_dir / "reorder"
    output_dir.mkdir(parents=True, exist_ok=True)
    if not RUST_BINDINGS_AVAILABLE:
        print("Error: Empirical training requires tai_p1_py. Install it first:")
        print("  cd tai-p1-py && PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1 maturin develop --release")
        return

    if dataset_workers is not None and dataset_workers <= 0:
        dataset_workers = None

    dev = resolve_training_device(device)
    print(f"Domain: {domain} ({num_chains} chains)")
    print(f"Chains: {active_chain_names}")
    print(f"PyTorch device: {dev}")
    if dev.type == "cuda" and torch.cuda.is_available():
        print(f"  CUDA: {torch.cuda.get_device_name(0)}")
    gil_note = "disabled" if not _gil_enabled() else "enabled"
    print(
        f"Python GIL: {gil_note} (dataset parallel default: {_effective_dataset_parallel_mode(dataset_parallel)})"
    )

    if domain == "image":
        image_dir = corpus_dir / "images"
        if image_dir.is_dir():
            corpus_dir = image_dir
            print(f"Image domain: auto-resolved corpus to {corpus_dir}")

    all_files = collect_corpus_files(corpus_dir)
    if domain == "text":
        all_files = [f for f in all_files if "images" not in f.parts]
    if max_docs is not None:
        all_files = all_files[:max_docs]
    print(f"Training corpus: {corpus_dir} — {len(all_files)} candidate files")

    model_base_name = generate_model_name(
        hidden_dim,
        learning_rate,
        epoch_sample_ratio,
        domain=domain,
    )

    use_wandb = wandb_project is not None and WANDB_AVAILABLE
    if use_wandb:
        try:
            wandb.init(
                project=wandb_project,
                name=wandb_run_name if wandb_run_name is not None else model_base_name,
                config={
                    "domain": domain,
                    "num_chains": num_chains,
                    "chain_names": active_chain_names,
                    "epochs": epochs,
                    "batch_size": batch_size,
                    "learning_rate": learning_rate,
                    "hidden_dim": hidden_dim,
                    "corpus_dir": str(corpus_dir),
                    "val_ratio": val_ratio,
                    "label_smoothing": label_smoothing,
                },
                settings=wandb.Settings(init_timeout=120),
            )
        except Exception as exc:
            print(f"Warning: W&B initialization failed ({exc}). Continuing without W&B logging.")
            use_wandb = False
    elif wandb_project is not None and not WANDB_AVAILABLE:
        print("Warning: wandb requested but not installed. Skipping W&B logging.")

    # Initialize cache
    cache = ChunkCache(cache_dir=cache_dir)
    cache_enabled = max_docs is None and max_chunks is None
    if not cache_enabled:
        print(
            "Cache disabled for this run because max_docs/max_chunks are set; "
            "saving a subset under the full-corpus cache key would poison future training runs"
        )
    cache_exists = cache_enabled and cache.exists(
        corpus_dir, 4096, True, SKIP_TRAINING_ARTIFACT_SUFFIXES, domain
    )

    train_features: np.ndarray | None = None
    train_labels: np.ndarray | None = None
    val_features: np.ndarray | None = None
    val_labels: np.ndarray | None = None
    train_group_ids: np.ndarray | None = None
    val_group_ids: np.ndarray | None = None
    val_chunks: list[bytes] | None = None

    def assign_split(
        features: np.ndarray,
        labels: np.ndarray,
        group_ids: np.ndarray,
        data_chunks: list[bytes],
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        list[bytes],
    ]:
        train_idx, val_idx = split_train_val_indices(labels, group_ids, val_ratio=val_ratio)
        return (
            features[train_idx],
            labels[train_idx],
            group_ids[train_idx],
            features[val_idx],
            labels[val_idx],
            group_ids[val_idx],
            [data_chunks[i] for i in val_idx],
        )

    # Try to load from cache first
    if cache_exists:
        print("\nLoading cached dataset...")
        loaded = cache.load(corpus_dir, 8192, True, SKIP_TRAINING_ARTIFACT_SUFFIXES, domain)
        if loaded:
            chunks, all_features, all_labels, all_group_ids = cache.get_data()
            print(f"  Loaded {len(chunks)} chunks from cache")

            if all_group_ids is None:
                print("  Cache missing source groups, regenerating...")
            else:
                # Apply max_chunks limit if specified (for cache, use balanced sampling by source)
                if max_chunks is not None and len(chunks) > max_chunks:
                    print(f"  Limiting to {max_chunks} chunks (from {len(chunks)})")
                    indices = sample_balanced_indices(
                        all_group_ids,
                        max_chunks,
                        np.random.RandomState(42),
                    )
                    chunks = [chunks[i] for i in indices]
                    all_features = all_features[indices]
                    all_labels = all_labels[indices]
                    all_group_ids = all_group_ids[indices]

                (
                    train_features,
                    train_labels,
                    train_group_ids,
                    val_features,
                    val_labels,
                    val_group_ids,
                    val_chunks,
                ) = assign_split(
                    all_features,
                    all_labels,
                    all_group_ids,
                    chunks,
                )
                print(f"  Train: {len(train_features)}, Val: {len(val_features)}")

    # Build dataset from scratch if not cached
    if train_features is None:
        print(f"\n{'=' * 70}")
        print("BUILDING DATASET (this will be cached for future epochs)")
        print(f"{'=' * 70}")

        print(f"\nLoading chunks from {len(all_files)} files...")
        iw = max(1, min(io_workers or 8, len(all_files), os.cpu_count() or 4))

        def _read_file(item: tuple[int, Path]) -> tuple[list[bytes], list[int]]:
            idx, path = item
            file_chunks = _file_to_chunks(path, 8192)
            return file_chunks, [idx] * len(file_chunks)

        chunks: list[bytes] = []
        group_ids_list: list[int] = []
        with ThreadPoolExecutor(max_workers=iw) as ex:
            for file_chunks, file_gids in tqdm(
                ex.map(_read_file, enumerate(all_files)),
                total=len(all_files),
                desc="Loading files",
                unit="file",
            ):
                chunks.extend(file_chunks)
                group_ids_list.extend(file_gids)
        all_group_ids = np.asarray(group_ids_list, dtype=np.int32)
        group_names = [str(f) for f in all_files]

        if not chunks:
            print("Error: No chunks loaded. Check corpus directory.")
            return

        # Apply max_chunks limit if specified (before expensive label computation)
        if max_chunks is not None and len(chunks) > max_chunks:
            print(f"\nLimiting to {max_chunks} chunks (from {len(chunks)})")
            selected_indices = sample_balanced_indices(
                all_group_ids,
                max_chunks,
                np.random.RandomState(42),
            )
            chunks = [chunks[i] for i in selected_indices]
            all_group_ids = all_group_ids[selected_indices]

        print(f"\nTotal chunks: {len(chunks)}")
        print("Creating empirical chain-classification dataset...")

        # Build dataset with progress bar
        dataset = TransformPolicyDataset(
            chunks,
            num_workers=dataset_workers,
            parallel_mode=dataset_parallel,
            desc="Computing empirical labels",
            valid_chains=active_valid_chains,
        )

        # Convert to numpy for caching and splitting
        all_features = dataset.features.numpy()
        all_labels = dataset.labels.numpy()

        # Split train/val
        (
            train_features,
            train_labels,
            train_group_ids,
            val_features,
            val_labels,
            val_group_ids,
            val_chunks,
        ) = assign_split(
            all_features,
            all_labels,
            all_group_ids,
            chunks,
        )
        print(f"  Train: {len(train_features)}, Val: {len(val_features)}")

        # Save to cache
        if cache_enabled:
            print("\nSaving to cache...")
            cache.initialize(
                corpus_dir=corpus_dir,
                block_size=4096,
                use_empirical=True,
                skip_suffixes=SKIP_TRAINING_ARTIFACT_SUFFIXES,
                chunks=chunks,
                features=all_features,
                labels=all_labels,
                groups=all_group_ids,
                group_names=group_names,
                domain=domain,
            )
            print(f"  Cache saved to: {cache._cache_path}")
        else:
            print("\nSkipping cache save for this limited diagnostic run")

    assert train_features is not None
    assert train_labels is not None
    assert val_features is not None
    assert val_labels is not None
    assert train_group_ids is not None
    assert val_group_ids is not None
    assert val_chunks is not None

    all_seen_labels = np.concatenate([train_labels, val_labels])
    train_label_distribution = _label_distribution(train_labels, active_chain_names)
    val_label_distribution = _label_distribution(val_labels, active_chain_names)
    all_label_distribution = _label_distribution(all_seen_labels, active_chain_names)
    train_label_set = set(np.unique(train_labels).tolist())
    val_label_set = set(np.unique(val_labels).tolist())
    unseen_val_labels = sorted(val_label_set - train_label_set)

    print(f"Train label support: {len(train_label_distribution)}/{num_chains} classes")
    print(f"  Train labels: {train_label_distribution}")
    print(f"  Val labels: {val_label_distribution}")
    if unseen_val_labels:
        unseen_names = [active_chain_names[idx] for idx in unseen_val_labels if idx < num_chains]
        print(f"Warning: validation contains labels unseen in train: {unseen_names}")

    if len(all_label_distribution) < 2:
        only_label = next(iter(all_label_distribution), "unknown")
        print(
            f"Warning: degenerate label distribution — only {only_label!r} across "
            f"{len(all_seen_labels)} chunks. Model will learn trivially."
        )

    # Create tensor datasets
    train_dataset = TensorDataset(
        torch.tensor(train_features, dtype=torch.float32),
        torch.tensor(train_labels, dtype=torch.long),
    )
    val_dataset = TensorDataset(
        torch.tensor(val_features, dtype=torch.float32),
        torch.tensor(val_labels, dtype=torch.long),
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
    model = LearnedReorderMLP(
        input_dim=32,
        hidden_dim=hidden_dim,
        num_classes=num_chains,
    )
    model.to(dev)
    class_weights, num_train_classes = _present_class_weights(train_labels, num_chains, weight_cap)

    # Build a fixed additive logit mask: 0 for present classes, -inf for absent.
    # Applying this mask to model outputs before every loss computation and argmax
    # ensures absent classes always have softmax probability exactly 0, which gives
    # them exactly 0 gradient — preventing their output weight rows from drifting
    # (via indirect hidden-layer updates) to dominate the softmax over long training runs.
    absent_mask = class_weights == 0.0
    logit_mask: torch.Tensor | None = None
    if absent_mask.any():
        _mask = np.where(absent_mask, float("-inf"), 0.0).astype(np.float32)
        logit_mask = torch.from_numpy(_mask).to(dev)
        print(
            f"  Absent classes ({absent_mask.sum()} / {num_chains}): "
            f"logit mask applied (−∞ → softmax 0, zero gradient)"
        )

    # Label smoothing requires distributing ε probability mass to all classes uniformly.
    # With a logit mask that forces absent class log-probs to -inf, the contribution
    # ε * (-inf) = nan, corrupting the loss.  Disable smoothing whenever a mask is active.
    effective_label_smoothing = label_smoothing if num_train_classes > 1 else 0.0
    if logit_mask is not None and effective_label_smoothing > 0.0:
        effective_label_smoothing = 0.0
        print("  Label smoothing disabled: incompatible with absent-class logit mask")
    present_weights = class_weights[class_weights > 0]
    print(
        f"Train-time class weighting: {num_train_classes}/{num_chains} classes | "
        f"weight range {present_weights.min():.3f}..{present_weights.max():.3f}"
    )
    if effective_label_smoothing != label_smoothing and logit_mask is None:
        print("Disabling label smoothing because the training split contains only one class")
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32, device=dev),
        label_smoothing=effective_label_smoothing,
    )
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=learning_rate * 1e-2
    )

    print(f"Model name base: {model_base_name}")

    print(f"\n{'=' * 70}")
    print("STARTING TRAINING")
    print(f"{'=' * 70}")
    print(
        f"Model: LearnedReorderMLP ({sum(p.numel() for p in model.parameters())} params, "
        f"chains={num_chains})"
    )
    print(f"Loss: cross_entropy (label_smoothing={effective_label_smoothing})")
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
    num_sources = len(np.unique(train_group_ids))

    # Training loop with per-epoch sampling
    for epoch in range(epochs):
        if early_stopped:
            break
        epoch_start = time.time()

        # Sample a fresh source-balanced subset of training data each epoch
        sample_size = max(num_sources, int(n_train * epoch_sample_ratio))
        sampled_idx = sample_balanced_indices(train_group_ids, sample_size, epoch_rng)
        epoch_features = train_features[sampled_idx]
        epoch_labels = train_labels[sampled_idx]

        epoch_dataset = TensorDataset(
            torch.tensor(epoch_features, dtype=torch.float32),
            torch.tensor(epoch_labels, dtype=torch.long),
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
            if logit_mask is not None:
                outputs = outputs + logit_mask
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
            model,
            val_dataset.tensors[0],
            val_dataset.tensors[1],
            dev,
            criterion,
            batch_size * 2,
            num_classes=num_chains,
            chain_names=active_chain_names,
            logit_mask=logit_mask,
        )
        val_loss = float(val_metrics["weighted_loss"])
        val_ce_loss = float(val_metrics["ce_loss"])
        val_acc = float(val_metrics["accuracy"])

        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        epoch_time = time.time() - epoch_start

        # Log to W&B
        if use_wandb:
            wandb.log(
                {
                    "epoch": epoch + 1,
                    "train_loss": avg_train_loss,
                    "val_loss": val_loss,
                    "val_ce_loss": val_ce_loss,
                    "val_accuracy": val_acc,
                    "val_macro_f1": float(val_metrics.get("macro_f1", 0)),
                    "val_macro_precision": float(val_metrics.get("macro_precision", 0)),
                    "val_macro_recall": float(val_metrics.get("macro_recall", 0)),
                    "val_prediction_entropy": float(val_metrics.get("prediction_entropy", 0)),
                    "epoch_time": epoch_time,
                    "learning_rate": current_lr,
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
                f"val_ce: {val_ce_loss:.4f} | "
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
        "layer2_weight": model.gate.weight.detach().cpu().numpy(),
        "layer2_bias": model.gate.bias.detach().cpu().numpy(),
        "layer3_weight": model.layer2.weight.detach().cpu().numpy(),
        "layer3_bias": model.layer2.bias.detach().cpu().numpy(),
        "layer4_weight": model.output.weight.detach().cpu().numpy(),
        "layer4_bias": model.output.bias.detach().cpu().numpy(),
    }

    weights_path = output_dir / f"{model_base_name}_weights.npz"
    np.savez(weights_path, **weights)
    print(f"Weights saved to {weights_path}")

    # Final evaluation on validation set
    final_metrics = evaluate_model_on_data(
        model,
        val_dataset.tensors[0],
        val_dataset.tensors[1],
        dev,
        criterion,
        batch_size,
        num_classes=num_chains,
        chain_names=active_chain_names,
        logit_mask=logit_mask,
    )
    print("\nFinal validation metrics:")
    print(f"  Weighted loss: {float(final_metrics['weighted_loss']):.4f}")
    print(f"  Cross-entropy: {float(final_metrics['ce_loss']):.4f}")
    print(f"  Accuracy: {float(final_metrics['accuracy']):.4f}")
    print(f"  Macro F1: {float(final_metrics.get('macro_f1', 0)):.4f}")
    print(f"  Macro Precision: {float(final_metrics.get('macro_precision', 0)):.4f}")
    print(f"  Macro Recall: {float(final_metrics.get('macro_recall', 0)):.4f}")
    print(f"  Prediction Entropy: {float(final_metrics.get('prediction_entropy', 0)):.4f}")

    print("\nPer-class recall:")
    for stats in cast(list[dict], final_metrics["per_class_stats"]):
        print(
            f"  [{stats['index']}] {stats['chain']}: "
            f"recall {stats['recall']:.4f} ({stats['correct']}/{stats['support']})"
        )

    print("\nConfusion matrix (rows=true, cols=pred):")
    print(np.array2string(cast(np.ndarray, final_metrics["confusion_matrix"]), max_line_width=200))

    regret_metrics = evaluate_model(
        model,
        val_chunks,
        dev,
        valid_chains=active_valid_chains,
        chain_names=active_chain_names,
        logit_mask=logit_mask,
    )
    print("\nValidation compression regret:")
    print(f"  Avg identity cost: {regret_metrics['avg_identity_cost']:.4f}")
    print(f"  Avg predicted cost: {regret_metrics['avg_predicted_cost']:.4f}")
    print(f"  Avg oracle cost: {regret_metrics['avg_oracle_cost']:.4f}")
    print(f"  Avg predicted regret vs oracle: {regret_metrics['avg_predicted_regret']:.4f}")
    print(f"  Avg identity regret vs oracle: {regret_metrics['avg_identity_regret']:.4f}")
    print(
        f"  Predicted improves over identity: {regret_metrics['predicted_beats_identity_rate']:.4f}"
    )
    print(f"  Oracle exact-match accuracy: {regret_metrics['exact_match_accuracy']:.4f}")

    # Temperature calibration on val set (post-hoc; does not affect argmax / Rust inference)
    temperature = _calibrate_temperature(
        model, val_dataset.tensors[0], val_dataset.tensors[1], dev, logit_mask
    )
    print(f"Temperature scaling: T = {temperature:.4f}")

    # Metadata
    present_class_indices = sorted(int(i) for i in np.where(~absent_mask)[0])
    metadata = {
        "domain": domain,
        "input_dim": 32,
        "hidden_dim": hidden_dim,
        "num_chains": num_chains,
        "temperature": temperature,
        "present_class_indices": present_class_indices,
        "action_names": ACTION_NAMES,
        "chain_names": active_chain_names,
        "chain_recipes": [list(recipe) for recipe in active_chain_recipes],
        "empirical_reference_models": list(EMPIRICAL_REFERENCE_MODELS),
        "epochs": epochs,
        "use_empirical": True,
        "sampling_strategy": "flat_file_iteration",
        "sampler_seed": sampler_seed,
        "num_files": len(all_files),
        "pytorch_device": str(dev),
        "device_request": device,
        "dataset_parallel": dataset_parallel,
        "dataset_workers": dataset_workers,
        "io_workers": io_workers,
        "gil_enabled": _gil_enabled(),
        "val_ratio": val_ratio,
        "label_smoothing": label_smoothing,
        "weight_cap": weight_cap,
        "final_val_loss": float(final_metrics["weighted_loss"]),
        "final_val_weighted_loss": float(final_metrics["weighted_loss"]),
        "final_val_ce_loss": float(final_metrics["ce_loss"]),
        "final_val_accuracy": float(final_metrics["accuracy"]),
        "final_val_macro_f1": float(final_metrics.get("macro_f1", 0)),
        "final_val_macro_precision": float(final_metrics.get("macro_precision", 0)),
        "final_val_macro_recall": float(final_metrics.get("macro_recall", 0)),
        "final_val_prediction_entropy": float(final_metrics.get("prediction_entropy", 0)),
        "final_val_confusion_matrix": cast(np.ndarray, final_metrics["confusion_matrix"]).tolist(),
        "final_val_per_class_stats": cast(list[dict], final_metrics["per_class_stats"]),
        "best_val_loss": best_val_loss,
        "training_time_minutes": total_time / 60,
        "num_train_samples": len(train_features),
        "num_val_samples": len(val_features),
        "validation_regret": regret_metrics,
    }
    metadata_path = output_dir / f"{domain}_learned_reorder_metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Metadata saved to {metadata_path}")

    bin_dir = Path("weights/bin")
    bin_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{domain}_reorder"
    for key, arr in weights.items():
        bin_path = bin_dir / f"{prefix}_{key}.bin"
        arr.astype(np.float32).tofile(bin_path)
    print(f"Binary weights exported to {bin_dir}/{prefix}_*.bin")

    present_classes_path = bin_dir / f"{prefix}_present_classes.bin"
    import struct as _struct

    with open(present_classes_path, "wb") as _f:
        _f.write(_struct.pack("<I", len(present_class_indices)))
        for _idx in present_class_indices:
            _f.write(_struct.pack("<I", _idx))
    print(
        f"Present class indices exported to {present_classes_path} ({len(present_class_indices)} classes)"
    )

    temperature_path = bin_dir / f"{prefix}_temperature.bin"
    with open(temperature_path, "wb") as _f:
        _f.write(_struct.pack("<f", temperature))
    print(f"Temperature exported to {temperature_path} (T={temperature:.4f})")

    # Finish W&B run
    if use_wandb:
        wandb.finish()


def evaluate_model(
    model: nn.Module,
    test_chunks: list[bytes],
    device: torch.device,
    valid_chains: list[list[str]] | None = None,
    chain_names: list[str] | None = None,
    logit_mask: torch.Tensor | None = None,
) -> dict:
    if valid_chains is None:
        valid_chains = VALID_CHAINS
    if chain_names is None:
        chain_names = CHAIN_NAMES
    model.eval()
    correct_predictions = 0
    total_identity_cost = 0.0
    total_predicted_cost = 0.0
    total_oracle_cost = 0.0
    predicted_beats_identity = 0

    if not test_chunks:
        return {
            "avg_identity_cost": 0.0,
            "avg_predicted_cost": 0.0,
            "avg_oracle_cost": 0.0,
            "avg_predicted_regret": 0.0,
            "avg_identity_regret": 0.0,
            "predicted_beats_identity_rate": 0.0,
            "exact_match_accuracy": 0.0,
        }

    with torch.no_grad():
        for chunk in tqdm(test_chunks, desc="Evaluating", unit="chunk"):
            feature_vec = torch.tensor(
                extract_reorder_feature_vector(chunk), dtype=torch.float32, device=device
            ).unsqueeze(0)

            logits = model(feature_vec)
            if logit_mask is not None:
                logits = logits + logit_mask
            predicted_index = int(logits.argmax(dim=1).item())
            predicted_actions = valid_chains[predicted_index]
            oracle_index = optimal_chain_index_for_block_empirical(chunk, valid_chains=valid_chains)
            oracle_actions = valid_chains[oracle_index]

            identity_cost = evaluate_transform_chain(chunk, valid_chains[0])

            try:
                predicted_cost = evaluate_transform_chain(chunk, predicted_actions)
            except Exception:
                predicted_cost = identity_cost

            try:
                oracle_cost = evaluate_transform_chain(chunk, oracle_actions)
            except Exception:
                oracle_cost = identity_cost

            total_identity_cost += identity_cost
            total_predicted_cost += predicted_cost
            total_oracle_cost += oracle_cost

            if predicted_index == oracle_index:
                correct_predictions += 1
            if predicted_cost < identity_cost:
                predicted_beats_identity += 1

    n = len(test_chunks)
    return {
        "avg_identity_cost": total_identity_cost / n,
        "avg_predicted_cost": total_predicted_cost / n,
        "avg_oracle_cost": total_oracle_cost / n,
        "avg_predicted_regret": (total_predicted_cost - total_oracle_cost) / n,
        "avg_identity_regret": (total_identity_cost - total_oracle_cost) / n,
        "predicted_beats_identity_rate": predicted_beats_identity / n,
        "exact_match_accuracy": correct_predictions / n,
    }
