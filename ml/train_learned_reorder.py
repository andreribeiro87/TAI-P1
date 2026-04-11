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

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, TensorDataset
from tqdm import tqdm

from ml.chunk_cache import ChunkCache
from ml.chunk_label_training_data import load_reorder_chunk_label_dataset
from ml.features import REORDER_INPUT_DIM, extract_features, extract_reorder_feature_vector
from ml.models import LearnedReorderMLP
from ml.sampler import (
    SKIP_TRAINING_ARTIFACT_SUFFIXES,
    BalancedGroupSampler,
    CorpusEpochSampler,
    DocumentScope,
    GroupedDocumentPath,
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
    "wfc": 7,
    "color_ycocg": 8,
    "row_predictor": 9,
    "byte_plane": 10,
    "stereo_mid_side": 11,
    "wavelet53": 12,
    "bcj_x86": 14,
}

ACTION_NAMES: dict[int, str] = {v: k for k, v in TRANSFORM_ACTIONS.items()}

RANDOM_CHAIN_RECIPES: list[tuple[int, ...]] = [
    (),  # identity — always used for near-random / high-entropy data
]

TEXT_CHAIN_RECIPES: list[tuple[int, ...]] = [
    (),
    (0, 1),
    (0, 1, 2),
    (3,),
    (3, 0, 1),
    (3, 0, 1, 2),
    (0,),
    (2, 0, 1, 2),
    (2,),
    (7,),
    (0, 7),
    (14,),
    (14, 0, 1),
]

IMAGE_CHAIN_RECIPES: list[tuple[int, ...]] = [
    (),
    (9,),
    (9, 10),
    (9, 0, 1),
    (9, 0, 1, 2),
    (9, 10, 0, 1),
    (9, 10, 0, 1, 2),
    (8, 9),
    (8, 9, 10),
    (8, 9, 0, 1),
    (8, 9, 0, 1, 2),
    (8, 9, 10, 0, 1),
    (8, 9, 10, 0, 1, 2),
    (10,),
    (10, 0, 1),
    (10, 0, 1, 2),
    (12,),
    (12, 10),
    (12, 0, 1),
    (12, 0, 1, 2),
    (12, 10, 0, 1),
    (12, 10, 0, 1, 2),
    (8, 12, 10),
    (8, 12, 0, 1),
    (8, 12, 0, 1, 2),
    (8, 12, 10, 0, 1),
    (8, 12, 10, 0, 1, 2),
    (3,),
    (3, 10),
    (3, 0, 1),
    (3, 0, 1, 2),
    (3, 10, 0, 1, 2),
    (8, 9, 3, 10, 0, 1, 2),
]

DOMAIN_CHAIN_RECIPES = {
    "text": TEXT_CHAIN_RECIPES,
    "image": IMAGE_CHAIN_RECIPES,
    "random": RANDOM_CHAIN_RECIPES,
}


def _normalize_domain(domain: str) -> str:
    normalized = domain.strip().lower()
    if normalized not in DOMAIN_CHAIN_RECIPES:
        raise ValueError(
            f"Unsupported domain: {domain}. Choose one of: {', '.join(sorted(DOMAIN_CHAIN_RECIPES))}"
        )
    return normalized


def chain_recipes_for_domain(domain: str) -> list[tuple[int, ...]]:
    return DOMAIN_CHAIN_RECIPES[_normalize_domain(domain)]


def chain_names_for_domain(domain: str) -> list[str]:
    names = []
    for recipe in chain_recipes_for_domain(domain):
        if not recipe:
            names.append(f"{domain}_identity")
        else:
            names.append(f"{domain}_" + "_".join(ACTION_NAMES[action] for action in recipe))
    return names


def chain_recipe_names_for_domain(domain: str) -> list[list[str]]:
    return [
        [ACTION_NAMES[action] for action in recipe] for recipe in chain_recipes_for_domain(domain)
    ]


def _nearest_chain_index(actions: list[int], domain: str) -> int:
    target = set(actions)
    best_index = 0
    best_score = float("inf")
    for chain_index, recipe in enumerate(chain_recipes_for_domain(domain)):
        score = len(target.symmetric_difference(recipe))
        if score < best_score:
            best_score = score
            best_index = chain_index
    return best_index


def _resolve_domain_corpus_dir(corpus_dir: Path, domain: str) -> Path:
    normalized = _normalize_domain(domain)
    if normalized == "image":
        nested = corpus_dir / "images"
        if nested.is_dir():
            return nested
    return corpus_dir


def generate_model_name(
    domain: str,
    hidden_dim: int,
    learning_rate: float,
    epoch_sample_ratio: float,
    use_empirical: bool,
) -> str:
    parts = [
        domain,
        "reorder",
        f"hdim-{hidden_dim}",
        f"lr-{learning_rate:g}".replace(".", "p"),
        f"esr-{epoch_sample_ratio}".replace(".", "p"),
        "empirical" if use_empirical else "heuristic",
    ]
    return "_".join(parts)


def rust_reorder_prefixes(domain: str) -> tuple[str, ...]:
    normalized = _normalize_domain(domain)
    if normalized == "image":
        return ("media_reorder", "image_reorder")
    if normalized == "random":
        return ("random_reorder",)
    return ("text_bin_reorder", "text_reorder")


def export_rust_reorder_artifacts(
    weights: dict[str, np.ndarray],
    present_class_indices: list[int],
    output_dir: Path,
    domain: str,
) -> None:
    rust_dir = output_dir / "bin"
    rust_dir.mkdir(parents=True, exist_ok=True)

    present_array = np.asarray(present_class_indices, dtype=np.uint32)
    present_count = np.asarray([len(present_class_indices)], dtype=np.uint32)

    for prefix in rust_reorder_prefixes(domain):
        for name, values in weights.items():
            np.asarray(values, dtype=np.float32).tofile(rust_dir / f"{prefix}_{name}.bin")

        with (rust_dir / f"{prefix}_present_classes.bin").open("wb") as handle:
            handle.write(present_count.tobytes())
            if present_array.size > 0:
                handle.write(present_array.tobytes())

    print(f"Rust artifacts saved to {rust_dir}")


def compute_entropy(data: bytes) -> float:
    if not RUST_BINDINGS_AVAILABLE:
        if len(data) == 0:
            return 0.0
        hist = np.bincount(np.frombuffer(data, dtype=np.uint8), minlength=256)
        probs = hist / len(data)
        probs = probs[probs > 0]
        return -np.sum(probs * np.log2(probs))
    return tai_p1_py.compute_entropy(data)


def transform_kinds_for_actions(actions: tuple[int, ...]) -> list:
    if not RUST_BINDINGS_AVAILABLE:
        raise RuntimeError("Rust bindings not available")

    kind_map = {
        0: tai_p1_py.PyTransformKind.BwtM03,
        1: tai_p1_py.PyTransformKind.Mtf,
        2: tai_p1_py.PyTransformKind.Rle,
        3: tai_p1_py.PyTransformKind.DeltaFirstOrder,
        4: tai_p1_py.PyTransformKind.DeltaSecondOrder,
        5: tai_p1_py.PyTransformKind.DeltaXor,
        7: tai_p1_py.PyTransformKind.Wfc,
        8: tai_p1_py.PyTransformKind.ColorYCoCg,
        9: tai_p1_py.PyTransformKind.RowPredictor,
        10: tai_p1_py.PyTransformKind.BytePlane,
        11: tai_p1_py.PyTransformKind.StereoMidSide,
        12: tai_p1_py.PyTransformKind.Wavelet53,
        14: tai_p1_py.PyTransformKind.BcjX86,
    }
    return [kind_map[action] for action in actions]


def looks_like_x86_elf(data: bytes) -> bool:
    if len(data) < 20 or data[:4] != b"\x7fELF":
        return False
    return data[18:20] in (b"\x03\x00", b"\x3e\x00")


def image_native_model_shortlist() -> list:
    if not RUST_BINDINGS_AVAILABLE:
        raise RuntimeError("Rust bindings not available")

    return [
        tai_p1_py.PyModelKind.Order0Adaptive,
        tai_p1_py.PyModelKind.FenwickOrder0,
        tai_p1_py.PyModelKind.Order1,
        tai_p1_py.PyModelKind.FenwickOrder1,
        tai_p1_py.PyModelKind.Order2,
        tai_p1_py.PyModelKind.FenwickOrder2,
        tai_p1_py.PyModelKind.Order3,
        tai_p1_py.PyModelKind.PpmLite,
        tai_p1_py.PyModelKind.PpmZ,
    ]


def text_native_model_shortlist() -> list:
    if not RUST_BINDINGS_AVAILABLE:
        raise RuntimeError("Rust bindings not available")

    return [
        tai_p1_py.PyModelKind.Order0Adaptive,
        tai_p1_py.PyModelKind.FenwickOrder0,
        tai_p1_py.PyModelKind.PpmZ,
    ]


def decode_image_native_sample(data: bytes) -> bytes:
    if not RUST_BINDINGS_AVAILABLE:
        raise RuntimeError("Rust bindings not available")

    result = tai_p1_py.apply_single_transform(data, tai_p1_py.PyTransformKind.ImageNativeStill)
    metadata = bytes(result.metadata)
    if not metadata:
        raise ValueError("input is not a supported still image")
    return bytes(result.data)


def evaluate_image_native_chain(data: bytes, actions: tuple[int, ...]) -> int:
    if not RUST_BINDINGS_AVAILABLE:
        raise RuntimeError("Rust bindings not available")

    results = tai_p1_py.evaluate_models(
        data,
        image_native_model_shortlist(),
        transform_kinds_for_actions(actions),
        False,
    )
    valid_sizes = [result.compressed_size for result in results if result.error is None]
    if not valid_sizes:
        raise RuntimeError("no valid model result for image-native chain")
    return min(valid_sizes)


def evaluate_text_chain_compressed_size(data: bytes, actions: tuple[int, ...]) -> int:
    if not RUST_BINDINGS_AVAILABLE:
        raise RuntimeError("Rust bindings not available")

    results = tai_p1_py.evaluate_models(
        data,
        text_native_model_shortlist(),
        transform_kinds_for_actions(actions),
        False,
    )
    valid_sizes = [result.compressed_size for result in results if result.error is None]
    if not valid_sizes:
        raise RuntimeError("no valid model result for text chain")
    return min(valid_sizes)


def evaluate_transform_chain(data: bytes, actions: tuple[int, ...]) -> float:
    if not RUST_BINDINGS_AVAILABLE:
        raise RuntimeError("Rust bindings not available")

    return float(evaluate_text_chain_compressed_size(data, actions))


def optimal_chain_for_block_empirical(data: bytes, domain: str) -> int:
    if not RUST_BINDINGS_AVAILABLE:
        raise RuntimeError("Rust bindings not available. Install tai_p1_py first.")

    normalized_domain = _normalize_domain(domain)

    if normalized_domain == "image":
        best_index = 0
        best_score = evaluate_image_native_chain(data, ())

        for chain_index, chain in enumerate(chain_recipes_for_domain(normalized_domain)):
            try:
                score = evaluate_image_native_chain(data, chain)
                if score < best_score:
                    best_score = score
                    best_index = chain_index
            except Exception:
                continue

        return best_index

    best_index = 0
    best_score = evaluate_text_chain_compressed_size(data, ())

    for chain_index, chain in enumerate(chain_recipes_for_domain(normalized_domain)):
        try:
            score = evaluate_text_chain_compressed_size(data, chain)
            if score < best_score:
                best_score = score
                best_index = chain_index
        except Exception:
            continue

    return best_index


def heuristic_chain_for_block(data: bytes, domain: str) -> int:
    return _nearest_chain_index(heuristic_transforms_for_block(data), domain)


def heuristic_transforms_for_block(data: bytes) -> list[int]:
    from ml.features import BlockType

    features = extract_features(data)
    actions = []

    if looks_like_x86_elf(data):
        actions.append(TRANSFORM_ACTIONS["bcj_x86"])

    if features["block_type"] == BlockType.TEXT:
        actions.append(TRANSFORM_ACTIONS["bwt"])
        actions.append(TRANSFORM_ACTIONS["mtf"])
        if features["run_density"] > 0.3:
            actions.append(TRANSFORM_ACTIONS["rle"])

    elif features["block_type"] == BlockType.BINARY:
        if features["bwt_benefit_estimate"] > 0.3:
            actions.append(TRANSFORM_ACTIONS["bwt"])
            actions.append(TRANSFORM_ACTIONS["mtf"])
            if features["run_density"] > 0.4:
                actions.append(TRANSFORM_ACTIONS["rle"])

    elif features["block_type"] == BlockType.NUMERICAL:
        if features["run_density"] > 0.5 and features["zero_density"] < 0.3:
            actions.append(TRANSFORM_ACTIONS["delta_first_order"])
        actions.append(TRANSFORM_ACTIONS["bwt"])
        actions.append(TRANSFORM_ACTIONS["mtf"])

    elif features["block_type"] == BlockType.REPETITIVE:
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
    pair: tuple[bytes, bool, str],
) -> tuple[np.ndarray, np.int64]:
    chunk, do_empirical, domain = pair
    vec = np.asarray(extract_reorder_feature_vector(chunk), dtype=np.float32)
    if do_empirical:
        label = optimal_chain_for_block_empirical(chunk, domain)
    else:
        label = heuristic_chain_for_block(chunk, domain)
    return vec, np.int64(label)


def _parallel_map_policy_rows(
    data_chunks: list[bytes],
    do_empirical: bool,
    domain: str,
    num_workers: int,
    parallel_mode: str,
    desc: str = "Computing labels",
) -> tuple[np.ndarray, np.ndarray]:
    pairs = [(c, do_empirical, domain) for c in data_chunks]
    if len(pairs) == 0:
        return np.zeros((0, REORDER_INPUT_DIM), dtype=np.float32), np.zeros((0,), dtype=np.int64)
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
    labs = np.asarray([r[1] for r in rows], dtype=np.int64)
    return feats, labs


class TransformPolicyDataset(Dataset):
    def __init__(
        self,
        data_chunks: list[bytes],
        domain: str,
        use_empirical: bool = True,
        num_workers: int | None = None,
        parallel_mode: str = "auto",
        desc: str = "Building dataset",
    ):
        do_empirical = bool(use_empirical and RUST_BINDINGS_AVAILABLE)
        nw = num_workers if num_workers is not None else _default_parallel_workers(len(data_chunks))
        unit_name = "samples" if domain == "image" else "chunks"
        print(
            f"  Building policy dataset: {len(data_chunks)} {unit_name}, "
            f"workers={max(1, min(nw, len(data_chunks)))}, "
            f"backend={_effective_dataset_parallel_mode(parallel_mode)}, "
            f"empirical_labels={do_empirical}"
        )
        feats, labs = _parallel_map_policy_rows(
            data_chunks, do_empirical, domain, nw, parallel_mode, desc=desc
        )
        self.features = torch.tensor(feats, dtype=torch.float32)
        self.labels = torch.tensor(labs, dtype=torch.long)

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


def load_chunks_from_grouped_paths(
    grouped_paths: list[GroupedDocumentPath],
    block_size: int = 4096,
    skip_suffixes: frozenset[str] = SKIP_TRAINING_ARTIFACT_SUFFIXES,
    io_workers: int | None = None,
    desc: str = "Loading files",
) -> tuple[list[bytes], np.ndarray, list[str]]:
    files: list[tuple[Path, int]] = []
    group_names = sorted({item.group for item in grouped_paths})
    group_to_id = {name: idx for idx, name in enumerate(group_names)}

    for item in grouped_paths:
        group_id = group_to_id[item.group]
        for file_path in _iter_candidate_files_under_document(item.path, skip_suffixes):
            files.append((file_path, group_id))

    if not files:
        return [], np.zeros((0,), dtype=np.int32), group_names

    if io_workers is not None:
        iw = max(1, min(io_workers, len(files)))
    else:
        iw = max(1, min(8, len(files), os.cpu_count() or 4))

    def read_one(item: tuple[Path, int]) -> tuple[list[bytes], list[int]]:
        file_path, group_id = item
        chunks = _file_to_chunks(file_path, block_size)
        return chunks, [group_id] * len(chunks)

    all_chunks: list[bytes] = []
    all_groups: list[int] = []
    if iw <= 1:
        for item in tqdm(files, desc=desc, unit="file"):
            chunks, groups = read_one(item)
            all_chunks.extend(chunks)
            all_groups.extend(groups)
        return all_chunks, np.asarray(all_groups, dtype=np.int32), group_names

    with ThreadPoolExecutor(max_workers=iw) as ex:
        for chunks, groups in tqdm(
            ex.map(read_one, files), total=len(files), desc=desc, unit="file"
        ):
            all_chunks.extend(chunks)
            all_groups.extend(groups)

    return all_chunks, np.asarray(all_groups, dtype=np.int32), group_names


def _file_to_image_native_sample(file_path: Path) -> bytes | None:
    try:
        data = file_path.read_bytes()
    except OSError:
        return None

    try:
        sample = decode_image_native_sample(data)
    except Exception:
        return None

    return sample if len(sample) >= 64 else None


def load_image_native_samples_from_paths(
    document_paths: list[Path],
    skip_suffixes: frozenset[str] = SKIP_TRAINING_ARTIFACT_SUFFIXES,
    io_workers: int | None = None,
    desc: str = "Loading image-native samples",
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

    if iw <= 1:
        samples: list[bytes] = []
        for fp in tqdm(files, desc=desc, unit="file"):
            sample = _file_to_image_native_sample(fp)
            if sample is not None:
                samples.append(sample)
        return samples

    samples = []
    with ThreadPoolExecutor(max_workers=iw) as ex:
        for sample in tqdm(
            ex.map(_file_to_image_native_sample, files), total=len(files), desc=desc, unit="file"
        ):
            if sample is not None:
                samples.append(sample)
    return samples


def load_image_native_samples_from_grouped_paths(
    grouped_paths: list[GroupedDocumentPath],
    skip_suffixes: frozenset[str] = SKIP_TRAINING_ARTIFACT_SUFFIXES,
    io_workers: int | None = None,
    desc: str = "Loading image-native samples",
) -> tuple[list[bytes], np.ndarray, list[str]]:
    files: list[tuple[Path, int]] = []
    group_names = sorted({item.group for item in grouped_paths})
    group_to_id = {name: idx for idx, name in enumerate(group_names)}

    for item in grouped_paths:
        group_id = group_to_id[item.group]
        for file_path in _iter_candidate_files_under_document(item.path, skip_suffixes):
            files.append((file_path, group_id))

    if not files:
        return [], np.zeros((0,), dtype=np.int32), group_names

    if io_workers is not None:
        iw = max(1, min(io_workers, len(files)))
    else:
        iw = max(1, min(8, len(files), os.cpu_count() or 4))

    def read_one(item: tuple[Path, int]) -> tuple[bytes, int] | None:
        file_path, group_id = item
        sample = _file_to_image_native_sample(file_path)
        if sample is None:
            return None
        return sample, group_id

    all_samples: list[bytes] = []
    all_groups: list[int] = []
    if iw <= 1:
        for item in tqdm(files, desc=desc, unit="file"):
            loaded = read_one(item)
            if loaded is None:
                continue
            sample, group_id = loaded
            all_samples.append(sample)
            all_groups.append(group_id)
        return all_samples, np.asarray(all_groups, dtype=np.int32), group_names

    with ThreadPoolExecutor(max_workers=iw) as ex:
        for loaded in tqdm(ex.map(read_one, files), total=len(files), desc=desc, unit="file"):
            if loaded is None:
                continue
            sample, group_id = loaded
            all_samples.append(sample)
            all_groups.append(group_id)

    return all_samples, np.asarray(all_groups, dtype=np.int32), group_names


def load_image_native_corpus_files(
    corpus_dir: Path,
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

    if iw <= 1:
        samples: list[bytes] = []
        for fp in tqdm(files, desc="Loading image-native corpus files", unit="file"):
            sample = _file_to_image_native_sample(fp)
            if sample is not None:
                samples.append(sample)
        return samples

    samples = []
    with ThreadPoolExecutor(max_workers=iw) as ex:
        for sample in tqdm(
            ex.map(_file_to_image_native_sample, files),
            total=len(files),
            desc="Loading image-native corpus files",
            unit="file",
        ):
            if sample is not None:
                samples.append(sample)
    return samples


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


def split_train_val_indices(
    n_samples: int,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.RandomState(seed)
    indices = rng.permutation(n_samples)
    if n_samples <= 1 or val_ratio <= 0:
        return indices, indices[:0]

    n_val = int(round(n_samples * val_ratio))
    n_val = max(1, n_val)
    n_val = min(n_val, n_samples - 1)
    train_idx = indices[: n_samples - n_val]
    val_idx = indices[n_samples - n_val :]
    return train_idx, val_idx


def _normalize_scheduler_name(name: str) -> str:
    normalized = name.strip().lower()
    aliases = {
        "none": "constant",
        "off": "constant",
        "const": "constant",
        "constant": "constant",
        "one-cycle": "onecycle",
        "onecycle": "onecycle",
        "warmup-cosine": "warmup-cosine",
        "cosine": "warmup-cosine",
    }
    if normalized not in aliases:
        raise ValueError(
            "scheduler must be one of: constant, onecycle, warmup-cosine"
        )
    return aliases[normalized]


def build_reorder_scheduler(
    optimizer: optim.Optimizer,
    scheduler_name: str,
    learning_rate: float,
    total_steps: int,
    warmup_fraction: float,
    final_lr_factor: float,
) -> optim.lr_scheduler.LRScheduler | None:
    normalized = _normalize_scheduler_name(scheduler_name)
    if normalized == "constant" or total_steps <= 0:
        return None

    if normalized == "onecycle":
        return optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=learning_rate,
            total_steps=total_steps,
            pct_start=max(0.01, min(0.8, warmup_fraction)),
            anneal_strategy="cos",
            cycle_momentum=False,
            div_factor=25.0,
            final_div_factor=max(1.0, 1.0 / max(final_lr_factor, 1e-6)),
        )

    warmup_steps = max(1, int(total_steps * warmup_fraction))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return max(1e-4, float(step + 1) / float(max(1, warmup_steps)))

        progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        cosine = 0.5 * (1.0 + np.cos(np.pi * min(max(progress, 0.0), 1.0)))
        return max(final_lr_factor, final_lr_factor + (1.0 - final_lr_factor) * cosine)

    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def build_soft_targets_from_chain_scores(
    chain_scores: np.ndarray,
    temperature: float,
) -> np.ndarray:
    if chain_scores.size == 0:
        return np.zeros_like(chain_scores, dtype=np.float32)

    finite_mask = np.isfinite(chain_scores)
    safe_scores = np.where(finite_mask, chain_scores, np.inf)
    row_best = np.min(safe_scores, axis=1, keepdims=True)
    regrets = np.where(finite_mask, safe_scores - row_best, np.inf)
    row_max = np.max(np.where(finite_mask, regrets, 0.0), axis=1, keepdims=True)
    scaled_regrets = np.where(
        finite_mask,
        regrets / np.maximum(row_max, 1e-6),
        np.inf,
    )
    logits = np.where(
        finite_mask,
        -scaled_regrets / max(temperature, 1e-6),
        -1e9,
    )
    logits -= np.max(logits, axis=1, keepdims=True)
    probs = np.exp(logits)
    probs *= finite_mask.astype(np.float32)
    probs_sum = np.sum(probs, axis=1, keepdims=True)
    probs_sum = np.maximum(probs_sum, 1e-6)
    return (probs / probs_sum).astype(np.float32)


def soft_cross_entropy(logits: torch.Tensor, soft_targets: torch.Tensor) -> torch.Tensor:
    return -(soft_targets * F.log_softmax(logits, dim=1)).sum(dim=1).mean()


def evaluate_model_on_data(
    model: nn.Module,
    features: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device,
    criterion: nn.Module,
    soft_targets: torch.Tensor | None = None,
    soft_target_alpha: float = 0.0,
    chain_scores: np.ndarray | None = None,
    top_k: int = 3,
    batch_size: int = 256,
) -> dict:
    """Evaluate model on a dataset."""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    total_topk_correct = 0
    regrets: list[np.ndarray] = []

    with torch.no_grad():
        n_samples = len(features)
        n_batches = (n_samples + batch_size - 1) // batch_size

        for i in range(n_batches):
            start = i * batch_size
            end = min(start + batch_size, n_samples)
            batch_feats = features[start:end].to(device)
            batch_labels = labels[start:end].to(device)
            batch_soft_targets = (
                soft_targets[start:end].to(device) if soft_targets is not None else None
            )

            outputs = model(batch_feats)
            hard_loss = criterion(outputs, batch_labels)
            if batch_soft_targets is not None and soft_target_alpha > 0.0:
                soft_loss = soft_cross_entropy(outputs, batch_soft_targets)
                loss = (1.0 - soft_target_alpha) * hard_loss + soft_target_alpha * soft_loss
            else:
                loss = hard_loss
            total_loss += loss.item() * (end - start)

            preds = outputs.argmax(dim=1)
            correct = (preds == batch_labels).sum().item()
            total_correct += correct
            k = max(1, min(top_k, outputs.shape[1]))
            topk = torch.topk(outputs, k=k, dim=1).indices
            topk_correct = (topk == batch_labels.unsqueeze(1)).any(dim=1).sum().item()
            total_topk_correct += topk_correct
            total_samples += end - start

            if chain_scores is not None:
                batch_regret = (
                    chain_scores[start:end, preds.cpu().numpy()]
                    - np.min(chain_scores[start:end], axis=1)
                )
                regrets.append(batch_regret.astype(np.float32))

    avg_loss = total_loss / total_samples if total_samples > 0 else 0
    accuracy = total_correct / total_samples if total_samples > 0 else 0
    topk_accuracy = total_topk_correct / total_samples if total_samples > 0 else 0

    result = {
        "loss": avg_loss,
        "accuracy": accuracy,
        "topk_accuracy": topk_accuracy,
        "num_samples": total_samples,
    }

    if regrets:
        regret_values = np.concatenate(regrets)
        result["mean_regret"] = float(np.mean(regret_values))
        result["median_regret"] = float(np.median(regret_values))
        result["max_regret"] = float(np.max(regret_values))

    return result


def compute_class_weights(
    labels: np.ndarray,
    num_classes: int,
    weight_cap: float,
) -> tuple[np.ndarray, np.ndarray]:
    counts = np.bincount(labels, minlength=num_classes).astype(np.int64)
    weights = np.ones(num_classes, dtype=np.float32)
    present = counts > 0
    if np.any(present):
        mean_count = counts[present].mean()
        raw = mean_count / counts[present]
        weights[present] = np.clip(raw, 1.0, weight_cap).astype(np.float32)
    return weights, counts


def sample_epoch_indices_by_label(
    labels: np.ndarray,
    sample_size: int,
    rng: np.random.RandomState,
) -> np.ndarray:
    unique_labels = np.unique(labels)
    if sample_size <= 0 or len(unique_labels) == 0:
        return np.zeros((0,), dtype=np.int64)

    targets = np.zeros(len(unique_labels), dtype=np.int64)
    if sample_size >= len(unique_labels):
        base, remainder = divmod(sample_size, len(unique_labels))
        targets[:] = base
        targets[:remainder] += 1
    else:
        chosen_classes = rng.choice(unique_labels, size=sample_size, replace=False)
        class_to_slot = {label: idx for idx, label in enumerate(unique_labels)}
        for label in chosen_classes:
            targets[class_to_slot[label]] += 1

    selected: list[np.ndarray] = []
    for class_idx, label in enumerate(unique_labels):
        target = int(targets[class_idx])
        if target <= 0:
            continue
        pool = np.flatnonzero(labels == label)
        replace = target > len(pool)
        chosen = rng.choice(pool, size=target, replace=replace)
        selected.append(np.asarray(chosen, dtype=np.int64))

    if not selected:
        return np.zeros((0,), dtype=np.int64)

    result = np.concatenate(selected)
    rng.shuffle(result)
    return result


def sample_epoch_indices_by_group(
    groups: np.ndarray,
    sample_size: int,
    rng: np.random.RandomState,
) -> np.ndarray:
    unique_groups = np.unique(groups)
    if sample_size <= 0 or len(unique_groups) == 0:
        return np.zeros((0,), dtype=np.int64)

    base, remainder = divmod(sample_size, len(unique_groups))
    selected: list[np.ndarray] = []
    for group_offset, group_id in enumerate(unique_groups):
        target = base + (1 if group_offset < remainder else 0)
        if target <= 0:
            continue
        pool = np.flatnonzero(groups == group_id)
        replace = target > len(pool)
        chosen = rng.choice(pool, size=target, replace=replace)
        selected.append(np.asarray(chosen, dtype=np.int64))

    if not selected:
        return np.zeros((0,), dtype=np.int64)

    result = np.concatenate(selected)
    rng.shuffle(result)
    return result


def sample_epoch_indices(
    labels: np.ndarray,
    sample_ratio: float,
    rng: np.random.RandomState,
    groups: np.ndarray | None = None,
) -> np.ndarray:
    sample_size = max(1, int(len(labels) * sample_ratio))
    if groups is not None and len(groups) == len(labels):
        return sample_epoch_indices_by_group(groups, sample_size, rng)
    return sample_epoch_indices_by_label(labels, sample_size, rng)


def train(
    corpus_dir: Path | None,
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
    patience: int = 0,
    min_delta: float = 1e-4,
    domain: str = "text",
    label_smoothing: float = 0.05,
    weight_cap: float = 3.0,
    scheduler: str = "onecycle",
    warmup_fraction: float = 0.12,
    final_lr_factor: float = 0.02,
    soft_target_alpha: float = 0.35,
    soft_target_temperature: float = 0.35,
    top_k_metric: int = 3,
    chunk_labels_dir: Path | None = None,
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
        epoch_sample_ratio: Fraction of training data to sample each epoch (0-1).
        patience: Early stopping patience in steps (0 = disabled). Default 0.
        min_delta: Minimum EMA improvement for early stopping. Default 1e-4.
        domain: Training domain ('text' or 'image').
        label_smoothing: Cross-entropy label smoothing.
        weight_cap: Maximum inverse-frequency class weight multiplier.
        scheduler: Learning-rate schedule (constant, onecycle, warmup-cosine).
        warmup_fraction: Fraction of training spent warming up the LR / delaying early stop.
        final_lr_factor: Final LR as a fraction of the peak LR for scheduled training.
        soft_target_alpha: Mixture weight for regret-aware soft targets when available.
        soft_target_temperature: Soft-target temperature over normalized chain regret.
        top_k_metric: Top-k chain hit rate to report on validation data.
        chunk_labels_dir: Directory produced by `label-chunks`; when set, trains from
            saved `chunk_labels` supervision instead of rebuilding labels from the corpus.
    """
    domain = _normalize_domain(domain)
    if corpus_dir is not None:
        corpus_dir = _resolve_domain_corpus_dir(corpus_dir, domain)
    if corpus_dir is None and chunk_labels_dir is None:
        raise ValueError("Provide either corpus_dir or chunk_labels_dir")
    if chunk_labels_dir is not None:
        chunk_labels_dir = chunk_labels_dir.resolve()
    output_dir = output_dir / "reorder"
    output_dir.mkdir(parents=True, exist_ok=True)
    if domain == "image" and not RUST_BINDINGS_AVAILABLE:
        print("Error: image-domain training requires tai_p1_py. Install it first:")
        print("  cd tai-p1-py && PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1 maturin develop --release")
        return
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
        domain,
        hidden_dim,
        learning_rate,
        epoch_sample_ratio,
        use_empirical,
    )

    # Initialize W&B if requested
    use_wandb = wandb_project is not None and WANDB_AVAILABLE
    if use_wandb:
        wandb.init(
            project=wandb_project,
            name=wandb_run_name if wandb_run_name is not None else model_base_name,
            config={
                "domain": domain,
                "epochs": epochs,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
                "hidden_dim": hidden_dim,
                "use_empirical": use_empirical,
                "corpus_dir": str(corpus_dir),
                "chunk_labels_dir": str(chunk_labels_dir) if chunk_labels_dir is not None else None,
                "val_ratio": val_ratio,
                "label_smoothing": label_smoothing,
                "weight_cap": weight_cap,
                "scheduler": scheduler,
                "warmup_fraction": warmup_fraction,
                "final_lr_factor": final_lr_factor,
                "soft_target_alpha": soft_target_alpha,
                "soft_target_temperature": soft_target_temperature,
                "top_k_metric": top_k_metric,
            },
        )
    elif wandb_project is not None and not WANDB_AVAILABLE:
        print("Warning: wandb requested but not installed. Skipping W&B logging.")

    # Initialize cache
    cache = ChunkCache(cache_dir=cache_dir)
    use_cache = max_docs is None and max_chunks is None
    if not use_cache:
        print("Subset-limited run detected; skipping shared chunk cache.")
    cache_exists = (
        chunk_labels_dir is None
        and corpus_dir is not None
        and use_cache
        and cache.exists(
            corpus_dir,
            4096,
            use_empirical,
            SKIP_TRAINING_ARTIFACT_SUFFIXES,
            domain,
        )
    )

    train_features: np.ndarray | None = None
    train_labels: np.ndarray | None = None
    val_features: np.ndarray | None = None
    val_labels: np.ndarray | None = None
    train_chain_scores: np.ndarray | None = None
    val_chain_scores: np.ndarray | None = None
    train_soft_targets_np: np.ndarray | None = None
    val_soft_targets_np: np.ndarray | None = None
    train_groups: np.ndarray | None = None
    group_names: list[str] = []
    chunk_label_info: dict[str, object] = {}

    epoch_sampler: CorpusEpochSampler | None = None
    image_sampler: BalancedGroupSampler | None = None
    trained_with_epoch_sampler = False

    if chunk_labels_dir is not None:
        print(f"Loading chunk-label supervision from {chunk_labels_dir}...")
        all_features, all_labels, chunk_label_info = load_reorder_chunk_label_dataset(
            chunk_labels_dir,
            max_chunks=max_chunks,
            expected_domain=domain,
        )
        train_idx, val_idx = split_train_val_indices(len(all_features), val_ratio=val_ratio)
        train_features = all_features[train_idx]
        train_labels = all_labels[train_idx]
        val_features = all_features[val_idx]
        val_labels = all_labels[val_idx]
        all_chain_scores = chunk_label_info.get("chain_scores")
        if isinstance(all_chain_scores, np.ndarray) and len(all_chain_scores) == len(all_features):
            train_chain_scores = all_chain_scores[train_idx]
            val_chain_scores = all_chain_scores[val_idx]
        print(
            f"  Loaded {len(all_features)} labeled chunks "
            f"(train={len(train_features)}, val={len(val_features)})"
        )

    if chunk_labels_dir is None and use_corpus_epoch_sampler:
        try:
            print("Indexing corpus for epoch sampling...")
            if domain == "image":
                image_sampler = BalancedGroupSampler(
                    corpus_root=corpus_dir,
                    sample_size=epoch_sample_size,
                    seed=sampler_seed,
                    allow_repeats=True,
                    skip_suffixes=SKIP_TRAINING_ARTIFACT_SUFFIXES,
                )
                image_sampler.index()
                trained_with_epoch_sampler = True
                total_docs = sum(len(paths) for paths in image_sampler.by_group.values())
                if image_sampler.sample_size is None:
                    image_sampler.sample_size = total_docs
                print(
                    f"BalancedGroupSampler: {total_docs} documents across "
                    f"{len(image_sampler.group_names)} image groups"
                )
            else:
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
            print(f"Warning: domain sampler not used ({err})")
            print(f"Falling back to flat scan (max {max_files} files).")
            epoch_sampler = None
            image_sampler = None

    # Try to load from cache first
    if cache_exists:
        print("\nLoading cached dataset...")
        loaded = cache.load(
            corpus_dir,
            4096,
            use_empirical,
            SKIP_TRAINING_ARTIFACT_SUFFIXES,
            domain,
        )
        if loaded:
            chunks, all_features, all_labels, all_groups = cache.get_data()
            group_names = cache._group_names
            unit_name = "samples" if domain == "image" else "chunks"
            print(f"  Loaded {len(chunks)} {unit_name} from cache")

            # Apply max_chunks limit if specified (for cache, we subsample the loaded data)
            if max_chunks is not None and len(chunks) > max_chunks:
                print(f"  Limiting to {max_chunks} {unit_name} (from {len(chunks)})")
                indices = np.random.RandomState(42).permutation(len(chunks))[:max_chunks]
                chunks = [chunks[i] for i in indices]
                all_features = all_features[indices]
                all_labels = all_labels[indices]
                if all_groups is not None:
                    all_groups = all_groups[indices]

            train_idx, val_idx = split_train_val_indices(len(all_features), val_ratio=val_ratio)
            train_features = all_features[train_idx]
            train_labels = all_labels[train_idx]
            val_features = all_features[val_idx]
            val_labels = all_labels[val_idx]
            if all_groups is not None:
                train_groups = all_groups[train_idx]
            print(f"  Train: {len(train_features)}, Val: {len(val_features)}")

    # Build dataset from scratch if not cached
    if chunk_labels_dir is None and train_features is None:
        print(f"\n{'=' * 70}")
        print("BUILDING DATASET (this will be cached for future epochs)")
        print(f"{'=' * 70}")

        chunk_groups: np.ndarray | None = None
        if image_sampler is not None:
            grouped_paths = image_sampler.sample_epoch(0)
            if max_docs is not None and len(grouped_paths) > max_docs:
                grouped_paths = grouped_paths[:max_docs]
                print(
                    f"\nSampling image epoch 0: {len(grouped_paths)} documents "
                    f"(limited to {max_docs})"
                )
            else:
                print(f"\nSampling image epoch 0: {len(grouped_paths)} documents")
            chunks, chunk_groups, group_names = load_image_native_samples_from_grouped_paths(
                grouped_paths,
                io_workers=io_workers,
                desc="Loading image-native samples (epoch 0)",
            )
        elif epoch_sampler is not None:
            paths = epoch_sampler.sample_epoch(0)
            if max_docs is not None and len(paths) > max_docs:
                paths = paths[:max_docs]
                print(f"\nSampling epoch 0: {len(paths)} documents (limited to {max_docs})")
            else:
                print(f"\nSampling epoch 0: {len(paths)} documents")
            if domain == "image":
                chunks = load_image_native_samples_from_paths(
                    paths,
                    io_workers=io_workers,
                    desc="Loading image-native samples (epoch 0)",
                )
            else:
                chunks = load_chunks_from_paths(
                    paths,
                    io_workers=io_workers,
                    desc="Loading chunks (epoch 0)",
                )
        else:
            print(f"Loading corpus from {corpus_dir} (flat scan)...")
            # For flat scan, max_docs controls how many files to process
            effective_max_files = max_docs if max_docs is not None else max_files
            if domain == "image":
                chunks = load_image_native_corpus_files(
                    corpus_dir,
                    max_files=effective_max_files,
                    io_workers=io_workers,
                )
            else:
                chunks = load_corpus_files(
                    corpus_dir, max_files=effective_max_files, io_workers=io_workers
                )

        if not chunks:
            print("Error: No training samples loaded. Check corpus directory.")
            return

        # Apply max_chunks limit if specified (before expensive label computation)
        if max_chunks is not None and len(chunks) > max_chunks:
            unit_name = "samples" if domain == "image" else "chunks"
            print(f"\nLimiting to {max_chunks} {unit_name} (from {len(chunks)})")
            rng = np.random.RandomState(42)
            selected_indices = rng.permutation(len(chunks))[:max_chunks]
            chunks = [chunks[i] for i in selected_indices]
            if chunk_groups is not None:
                chunk_groups = chunk_groups[selected_indices]

        unit_name = "samples" if domain == "image" else "chunks"
        print(f"\nTotal {unit_name}: {len(chunks)}")
        print(f"Creating {domain} dataset with empirical={use_empirical}...")

        # Build dataset with progress bar
        dataset = TransformPolicyDataset(
            chunks,
            domain=domain,
            use_empirical=use_empirical,
            num_workers=dataset_workers,
            parallel_mode=dataset_parallel,
            desc=f"Computing {domain} chain labels",
        )

        # Convert to numpy for caching and splitting
        all_features = dataset.features.numpy()
        all_labels = dataset.labels.numpy()

        train_idx, val_idx = split_train_val_indices(len(all_features), val_ratio=val_ratio)
        train_features = all_features[train_idx]
        train_labels = all_labels[train_idx]
        val_features = all_features[val_idx]
        val_labels = all_labels[val_idx]
        if chunk_groups is not None:
            train_groups = chunk_groups[train_idx]
        print(f"  Train: {len(train_features)}, Val: {len(val_features)}")

        # Save to cache
        if use_cache:
            print("\nSaving to cache...")
            cache.initialize(
                corpus_dir=corpus_dir,
                block_size=4096,
                use_empirical=use_empirical,
                skip_suffixes=SKIP_TRAINING_ARTIFACT_SUFFIXES,
                chunks=chunks,
                features=all_features,
                labels=all_labels,
                groups=chunk_groups,
                group_names=group_names,
                domain=domain,
            )
            print(f"  Cache saved to: {cache._cache_path}")

    if train_features is None or train_labels is None or val_features is None or val_labels is None:
        raise RuntimeError("Training dataset was not initialized")

    if train_chain_scores is not None and val_chain_scores is not None:
        train_soft_targets_np = build_soft_targets_from_chain_scores(
            train_chain_scores,
            soft_target_temperature,
        )
        val_soft_targets_np = build_soft_targets_from_chain_scores(
            val_chain_scores,
            soft_target_temperature,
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

    chain_recipes = chain_recipes_for_domain(domain)
    chain_names = chain_names_for_domain(domain)
    num_classes = len(chain_recipes)
    class_weights_np, class_counts = compute_class_weights(train_labels, num_classes, weight_cap)

    # Initialize model
    model = LearnedReorderMLP(input_dim=REORDER_INPUT_DIM, hidden_dim=hidden_dim, num_classes=num_classes)
    model.to(dev)
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights_np, dtype=torch.float32, device=dev),
        label_smoothing=label_smoothing,
    )
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    estimated_steps_per_epoch = max(
        1,
        (max(1, int(len(train_features) * epoch_sample_ratio)) + batch_size - 1) // batch_size,
    )
    total_scheduler_steps = max(1, epochs * estimated_steps_per_epoch)
    lr_scheduler = build_reorder_scheduler(
        optimizer,
        scheduler_name=scheduler,
        learning_rate=learning_rate,
        total_steps=total_scheduler_steps,
        warmup_fraction=warmup_fraction,
        final_lr_factor=final_lr_factor,
    )
    warmup_epochs = max(0, int(np.ceil(epochs * warmup_fraction)))

    print(f"Model name base: {model_base_name}")

    print(f"\n{'=' * 70}")
    print("STARTING TRAINING")
    print(f"{'=' * 70}")
    print(f"Model: LearnedReorderMLP ({sum(p.numel() for p in model.parameters())} params)")
    print(f"Domain: {domain} ({num_classes} chains)")
    print(
        f"Loss: cross_entropy + soft targets "
        f"(label_smoothing={label_smoothing}, weight_cap={weight_cap}, "
        f"soft_target_alpha={soft_target_alpha if train_soft_targets_np is not None else 0.0}, "
        f"soft_target_temperature={soft_target_temperature})"
    )
    print(
        f"Scheduler: {_normalize_scheduler_name(scheduler)} "
        f"(warmup_fraction={warmup_fraction}, final_lr_factor={final_lr_factor})"
    )
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")

    best_val_loss = float("inf")
    best_monitor = float("inf")
    training_start_time = time.time()

    ema_loss: float | None = None
    ema_decay = 0.99
    epochs_without_improvement = 0
    best_state_dict = None
    early_stopped = False
    global_step = 0
    monitor_name = "mean_regret" if val_chain_scores is not None else "loss"

    if patience > 0:
        print(
            f"Early stopping: patience={patience} validation checks, min_delta={min_delta}, "
            f"monitor={monitor_name}, warmup_epochs={warmup_epochs}"
        )

    epoch_rng = np.random.RandomState(sampler_seed if sampler_seed is not None else 42)

    # Training loop with per-epoch sampling
    for epoch in range(epochs):
        if early_stopped:
            break
        epoch_start = time.time()

        # Sample a fresh subset of training data each epoch
        sampled_idx = sample_epoch_indices(
            train_labels,
            epoch_sample_ratio,
            epoch_rng,
            groups=train_groups if domain == "image" else None,
        )
        sample_size = len(sampled_idx)
        epoch_features = train_features[sampled_idx]
        epoch_labels = train_labels[sampled_idx]
        epoch_soft_targets = (
            train_soft_targets_np[sampled_idx] if train_soft_targets_np is not None else None
        )

        if epoch_soft_targets is not None:
            epoch_dataset = TensorDataset(
                torch.tensor(epoch_features, dtype=torch.float32),
                torch.tensor(epoch_labels, dtype=torch.long),
                torch.tensor(epoch_soft_targets, dtype=torch.float32),
            )
        else:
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
        for batch in pbar:
            features = batch[0].to(dev, non_blocking=dev.type == "cuda")
            labels = batch[1].to(dev, non_blocking=dev.type == "cuda")
            batch_soft_targets = (
                batch[2].to(dev, non_blocking=dev.type == "cuda") if len(batch) > 2 else None
            )

            optimizer.zero_grad()
            outputs = model(features)
            hard_loss = criterion(outputs, labels)
            if batch_soft_targets is not None and soft_target_alpha > 0.0:
                soft_loss = soft_cross_entropy(outputs, batch_soft_targets)
                loss_val = (1.0 - soft_target_alpha) * hard_loss + soft_target_alpha * soft_loss
            else:
                loss_val = hard_loss
            loss_val.backward()
            optimizer.step()
            if lr_scheduler is not None:
                lr_scheduler.step()

            step_loss = loss_val.item()
            train_loss += step_loss
            global_step += 1

            ema_loss = (
                step_loss
                if ema_loss is None
                else ema_decay * ema_loss + (1 - ema_decay) * step_loss
            )

            postfix = {"loss": f"{step_loss:.4f}"}
            if ema_loss is not None:
                postfix["ema"] = f"{ema_loss:.4f}"
            postfix["lr"] = f"{optimizer.param_groups[0]['lr']:.5f}"
            pbar.set_postfix(postfix)

        avg_train_loss = train_loss / max(len(epoch_loader), 1)

        # Validation
        val_metrics = evaluate_model_on_data(
            model,
            val_dataset.tensors[0],
            val_dataset.tensors[1],
            dev,
            criterion,
            soft_targets=(
                torch.tensor(val_soft_targets_np, dtype=torch.float32)
                if val_soft_targets_np is not None
                else None
            ),
            soft_target_alpha=soft_target_alpha,
            chain_scores=val_chain_scores,
            top_k=top_k_metric,
            batch_size=batch_size * 2,
        )
        val_loss = val_metrics["loss"]
        val_acc = val_metrics["accuracy"]
        val_topk = val_metrics["topk_accuracy"]
        best_val_loss = min(best_val_loss, val_loss)
        monitor_value = float(val_metrics.get(monitor_name, val_loss))

        epoch_time = time.time() - epoch_start

        # Log to W&B
        if use_wandb:
            wandb.log(
                {
                    "epoch": epoch + 1,
                    "train_loss": avg_train_loss,
                    "val_loss": val_loss,
                    "val_accuracy": val_acc,
                    f"val_top{top_k_metric}_accuracy": val_topk,
                    "epoch_time": epoch_time,
                    "learning_rate": optimizer.param_groups[0]["lr"],
                    "ema_loss": ema_loss,
                    "global_step": global_step,
                    **{
                        key: value
                        for key, value in val_metrics.items()
                        if key not in {"loss", "accuracy", "topk_accuracy", "num_samples"}
                    },
                }
            )

        # Print progress
        if (epoch + 1) % log_interval == 0 or epoch == 0:
            print(
                f"Epoch {epoch + 1}/{epochs} | "
                f"train_loss: {avg_train_loss:.4f} | "
                f"val_loss: {val_loss:.4f} | "
                f"val_acc: {val_acc:.4f} | "
                f"val_top{top_k_metric}: {val_topk:.4f} | "
                + (
                    f"val_regret: {val_metrics['mean_regret']:.4f} | "
                    if "mean_regret" in val_metrics
                    else ""
                )
                + f"lr: {optimizer.param_groups[0]['lr']:.5f} | "
                f"time: {epoch_time:.1f}s"
            )

        if monitor_value < best_monitor - min_delta:
            best_monitor = monitor_value
            epochs_without_improvement = 0
            best_state_dict = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            best_model_path = output_dir / f"{model_base_name}_best.pt"
            torch.save(
                {k: v.detach().cpu() for k, v in model.state_dict().items()},
                best_model_path,
            )
        elif patience > 0 and epoch + 1 > warmup_epochs:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(
                    f"\nEarly stopping at epoch {epoch + 1} "
                    f"(best {monitor_name}={best_monitor:.4f})"
                )
                early_stopped = True

    total_time = time.time() - training_start_time
    print(f"\nTraining completed in {total_time / 60:.1f} minutes")

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)
        print(f"Restored best model ({monitor_name}={best_monitor:.4f})")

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
        "layer3_weight": model.hidden.weight.detach().cpu().numpy(),
        "layer3_bias": model.hidden.bias.detach().cpu().numpy(),
        "layer4_weight": model.output.weight.detach().cpu().numpy(),
        "layer4_bias": model.output.bias.detach().cpu().numpy(),
    }

    weights_path = output_dir / f"{model_base_name}_weights.npz"
    np.savez(weights_path, **weights)
    print(f"Weights saved to {weights_path}")

    present_class_indices = [int(idx) for idx, count in enumerate(class_counts) if count > 0]
    export_rust_reorder_artifacts(weights, present_class_indices, output_dir, domain)

    # Final evaluation on validation set
    final_metrics = evaluate_model_on_data(
        model,
        val_dataset.tensors[0],
        val_dataset.tensors[1],
        dev,
        criterion,
        soft_targets=(
            torch.tensor(val_soft_targets_np, dtype=torch.float32)
            if val_soft_targets_np is not None
            else None
        ),
        soft_target_alpha=soft_target_alpha,
        chain_scores=val_chain_scores,
        top_k=top_k_metric,
        batch_size=batch_size,
    )
    print("\nFinal validation metrics:")
    print(f"  Loss: {final_metrics['loss']:.4f}")
    print(f"  Accuracy: {final_metrics['accuracy']:.4f}")
    print(f"  Top-{top_k_metric} Accuracy: {final_metrics['topk_accuracy']:.4f}")
    if "mean_regret" in final_metrics:
        print(f"  Mean Regret: {final_metrics['mean_regret']:.4f}")
        print(f"  Median Regret: {final_metrics['median_regret']:.4f}")

    # Metadata
    metadata = {
        "input_dim": REORDER_INPUT_DIM,
        "hidden_dim": hidden_dim,
        "num_classes": num_classes,
        "domain": domain,
        "sample_representation": "decoded_image_native_raw"
        if domain == "image"
        else "chunk_label_dataset_raw_mlp_features"
        if chunk_labels_dir is not None
        else "file_bytes_chunks",
        "chain_names": chain_names,
        "chain_recipes": chain_recipe_names_for_domain(domain),
        "image_native_model_shortlist": [
            "order0-adaptive",
            "fenwick-order0",
            "order1",
            "fenwick-order1",
            "order2",
            "fenwick-order2",
            "order3",
            "ppm-lite",
            "ppmz",
        ]
        if domain == "image"
        else [],
        "present_class_indices": present_class_indices,
        "temperature": 1.0,
        "class_counts": class_counts.tolist(),
        "class_weights": class_weights_np.tolist(),
        "scheduler": _normalize_scheduler_name(scheduler),
        "warmup_fraction": warmup_fraction,
        "final_lr_factor": final_lr_factor,
        "soft_target_alpha": soft_target_alpha,
        "soft_target_temperature": soft_target_temperature,
        "top_k_metric": top_k_metric,
        "epochs": epochs,
        "use_empirical": use_empirical,
        "use_corpus_epoch_sampler": trained_with_epoch_sampler,
        "training_data_source": "chunk-labels" if chunk_labels_dir is not None else "corpus",
        "chunk_labels_dir": str(chunk_labels_dir) if chunk_labels_dir is not None else None,
        "chunk_label_dataset_objective": chunk_label_info.get("metadata", {}).get("objective")
        if chunk_label_info
        else None,
        "chunk_label_dataset_block_size": chunk_label_info.get("metadata", {}).get("block_size")
        if chunk_label_info
        else None,
        "chunk_label_dataset_rows": chunk_label_info.get("num_rows") if chunk_label_info else None,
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
        f"final_val_top{top_k_metric}_accuracy": final_metrics["topk_accuracy"],
        "final_val_mean_regret": final_metrics.get("mean_regret"),
        "final_val_median_regret": final_metrics.get("median_regret"),
        "best_val_loss": best_val_loss,
        "best_monitor_name": monitor_name,
        "best_monitor_value": best_monitor,
        "training_time_minutes": total_time / 60,
        "num_train_samples": len(train_features),
        "num_val_samples": len(val_features),
        "group_names": group_names,
    }
    metadata_path = output_dir / f"{domain}_learned_reorder_metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Metadata saved to {metadata_path}")

    # Finish W&B run
    if use_wandb:
        wandb.finish()


def evaluate_model(model: nn.Module, test_chunks: list[bytes], domain: str = "text") -> dict:
    model.eval()
    correct_predictions = 0
    total_original_size = 0.0
    total_predicted_size = 0.0
    total_best_size = 0.0

    with torch.no_grad():
        for chunk in tqdm(test_chunks, desc="Evaluating", unit="chunk"):
            feature_vec = torch.tensor(
                extract_reorder_feature_vector(chunk), dtype=torch.float32
            ).unsqueeze(0)

            logits = model(feature_vec).squeeze(0)
            predicted_index = int(logits.argmax().item())
            predicted_actions = list(chain_recipes_for_domain(domain)[predicted_index])

            original_size = evaluate_transform_chain(chunk, ())
            best_index = optimal_chain_for_block_empirical(chunk, domain)
            best_actions = list(chain_recipes_for_domain(domain)[best_index])

            if predicted_actions:
                try:
                    predicted_size = evaluate_transform_chain(chunk, tuple(predicted_actions))
                except Exception:
                    predicted_size = original_size
            else:
                predicted_size = original_size

            if best_actions:
                best_size = evaluate_transform_chain(chunk, tuple(best_actions))
            else:
                best_size = original_size

            total_original_size += original_size
            total_predicted_size += predicted_size
            total_best_size += best_size

            if predicted_index == best_index:
                correct_predictions += 1

    n = len(test_chunks)
    return {
        "avg_original_compressed_size": total_original_size / n,
        "avg_predicted_compressed_size": total_predicted_size / n,
        "avg_best_compressed_size": total_best_size / n,
        "exact_match_accuracy": correct_predictions / n,
    }
