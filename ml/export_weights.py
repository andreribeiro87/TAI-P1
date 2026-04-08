"""Export PyTorch checkpoints to Rust-compatible artifacts.

The learned-reorder runtime expects flat binary arrays in `weights/bin/` for the
two routed domain heads. Training already writes those artifacts, but this module
also supports exporting them later from an existing checkpoint plus metadata.

Usage:
    python -m ml.export_weights --model-path ./weights/reorder/text_model_best.pt
    python -m ml.export_weights --model-path ./weights/reorder/image_model_best.pt --domain image
"""

from __future__ import annotations

import json
import struct
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn as nn

from ml.models import LearnedReorderMLP

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from ml.knn import KNNBytePredictor
    from ml.mondrian_forest import MondrianForest as PythonMondrianForest


REORDER_STATE_KEYS = frozenset(
    {
        "layer1.weight",
        "layer1.bias",
        "gate.weight",
        "gate.bias",
        "hidden.weight",
        "hidden.bias",
        "output.weight",
        "output.bias",
    }
)

LEGACY_REORDER_STATE_KEYS = frozenset(
    {
        "layer1.weight",
        "layer1.bias",
        "gate.weight",
        "gate.bias",
        "layer2.weight",
        "layer2.bias",
        "output.weight",
        "output.bias",
    }
)

KNN_BOOTSTRAP_MAGIC = b"KNN1"
MONDRIAN_BOOTSTRAP_MAGIC = b"MNF1"
BOOTSTRAP_VERSION = 1


def export_mlp_weights(model: nn.Module, output_dir: Path, prefix: str) -> dict[str, Path]:
    """Export MLP weights to separate binary files.

    Creates:
    - {prefix}_layer1_weight.bin: Layer 1 weights as f32 array
    - {prefix}_layer1_bias.bin: Layer 1 bias
    - {prefix}_layer2_weight.bin: Layer 2 weights
    - {prefix}_layer2_bias.bin: Layer 2 bias
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = {}

    children = list(model.children())
    linear_layers = [c for c in children if isinstance(c, nn.Linear)]

    for i, layer in enumerate(linear_layers):
        weight_path = output_dir / f"{prefix}_layer{i + 1}_weight.bin"
        bias_path = output_dir / f"{prefix}_layer{i + 1}_bias.bin"

        weight_np: NDArray[np.float32] = layer.weight.detach().cpu().numpy()
        bias_np: NDArray[np.float32] = layer.bias.detach().cpu().numpy()

        weight_np.tofile(weight_path)
        bias_np.tofile(bias_path)

        paths[f"layer{i + 1}_weight"] = weight_path
        paths[f"layer{i + 1}_bias"] = bias_path

        print(f"Exported layer {i + 1}: weight {weight_np.shape}, bias {bias_np.shape}")

    return paths


def _checkpoint_to_state_dict(checkpoint: Any) -> dict[str, torch.Tensor]:
    if hasattr(checkpoint, "state_dict"):
        state_dict = checkpoint.state_dict()
        if isinstance(state_dict, Mapping):
            return dict(state_dict)

    if isinstance(checkpoint, Mapping):
        if "model_state_dict" in checkpoint and isinstance(checkpoint["model_state_dict"], Mapping):
            return dict(checkpoint["model_state_dict"])
        if all(isinstance(value, torch.Tensor) for value in checkpoint.values()):
            return dict(checkpoint)

    raise ValueError("Unsupported checkpoint format")


def load_checkpoint_state_dict(model_path: Path) -> dict[str, torch.Tensor]:
    checkpoint = torch.load(model_path, map_location="cpu")
    return _checkpoint_to_state_dict(checkpoint)


def is_learned_reorder_state_dict(state_dict: Mapping[str, torch.Tensor]) -> bool:
    return REORDER_STATE_KEYS.issubset(state_dict.keys()) or LEGACY_REORDER_STATE_KEYS.issubset(
        state_dict.keys()
    )


def normalize_learned_reorder_state_dict(
    state_dict: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    normalized = dict(state_dict)
    if REORDER_STATE_KEYS.issubset(normalized.keys()):
        return normalized
    if LEGACY_REORDER_STATE_KEYS.issubset(normalized.keys()):
        normalized["hidden.weight"] = normalized["layer2.weight"]
        normalized["hidden.bias"] = normalized["layer2.bias"]
        normalized.pop("layer2.weight", None)
        normalized.pop("layer2.bias", None)
        return normalized
    raise ValueError("Checkpoint is not a learned-reorder state dict")


def _normalize_reorder_domain(domain: str) -> str:
    normalized = domain.strip().lower().replace("-", "_")
    if normalized in {"text", "text_bin", "textbinary", "binary"}:
        return "text"
    if normalized in {"image", "media"}:
        return "image"
    raise ValueError(f"Unsupported learned-reorder domain: {domain}")


def _rust_reorder_prefixes(domain: str) -> tuple[str, ...]:
    normalized = _normalize_reorder_domain(domain)
    if normalized == "image":
        return ("media_reorder", "image_reorder")
    return ("text_bin_reorder", "text_reorder")


def export_rust_reorder_artifacts(
    weights: Mapping[str, np.ndarray],
    present_class_indices: list[int],
    output_dir: Path,
    domain: str,
) -> Path:
    rust_dir = output_dir / "bin"
    rust_dir.mkdir(parents=True, exist_ok=True)

    present_array = np.asarray(present_class_indices, dtype=np.uint32)
    present_count = np.asarray([len(present_class_indices)], dtype=np.uint32)

    for prefix in _rust_reorder_prefixes(domain):
        for name, values in weights.items():
            np.asarray(values, dtype=np.float32).tofile(rust_dir / f"{prefix}_{name}.bin")

        with (rust_dir / f"{prefix}_present_classes.bin").open("wb") as handle:
            handle.write(present_count.tobytes())
            if present_array.size > 0:
                handle.write(present_array.tobytes())

    return rust_dir


def _repo_root_for(path: Path) -> Path:
    current = path.resolve()
    for candidate in (current, *current.parents):
        if (candidate / "pyproject.toml").exists() or (candidate / "Cargo.toml").exists():
            return candidate
    return Path.cwd()


def _infer_reorder_domain(
    model_path: Path,
    num_classes: int,
    metadata: Mapping[str, Any] | None,
    domain: str | None,
) -> str:
    if domain is not None:
        return _normalize_reorder_domain(domain)

    if metadata is not None and isinstance(metadata.get("domain"), str):
        return _normalize_reorder_domain(str(metadata["domain"]))

    stem = model_path.stem.lower()
    if "image" in stem or "media" in stem:
        return "image"
    if "text" in stem or "text_bin" in stem:
        return "text"

    if num_classes == 33:
        return "image"
    return "text"


def _load_json(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.exists():
        return None
    with path.open() as handle:
        data = json.load(handle)
    if isinstance(data, dict):
        return data
    raise ValueError(f"Metadata at {path} is not a JSON object")


def _metadata_num_classes(metadata: Mapping[str, Any] | None) -> int | None:
    if metadata is None:
        return None
    for key in ("num_classes", "num_chains", "num_actions"):
        value = metadata.get(key)
        if isinstance(value, int):
            return int(value)
    return None


def resolve_reorder_metadata_path(
    model_path: Path,
    num_classes: int,
    metadata_path: Path | None = None,
    domain: str | None = None,
) -> Path | None:
    if metadata_path is not None:
        return metadata_path if metadata_path.exists() else None

    repo_root = _repo_root_for(model_path)
    candidate_domains: list[str] = []
    if domain is not None:
        candidate_domains.append(_normalize_reorder_domain(domain))
    else:
        stem = model_path.stem.lower()
        if "image" in stem or "media" in stem or num_classes == 33:
            candidate_domains.append("image")
        if "text" in stem or "text_bin" in stem or num_classes == 24:
            candidate_domains.append("text")
    for fallback in ("text", "image"):
        if fallback not in candidate_domains:
            candidate_domains.append(fallback)

    candidate_dirs = [
        model_path.parent,
        model_path.parent / "reorder",
        model_path.parent.parent,
        repo_root / "weights" / "reorder",
        repo_root / "ml" / "weights" / "reorder",
    ]

    seen: set[Path] = set()
    candidates: list[Path] = []
    for candidate_domain in candidate_domains:
        for directory in candidate_dirs:
            candidates.append(directory / f"{candidate_domain}_learned_reorder_metadata.json")
    for directory in candidate_dirs:
        candidates.append(directory / "learned_reorder_metadata.json")

    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if candidate.exists():
            return candidate

    return None


def export_learned_reorder_checkpoint(
    model_path: Path,
    output_dir: Path,
    model_name: str | None = None,
    metadata_path: Path | None = None,
    domain: str | None = None,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)

    state_dict = load_checkpoint_state_dict(model_path)
    if not is_learned_reorder_state_dict(state_dict):
        raise ValueError(f"{model_path} is not a learned-reorder checkpoint")

    state_dict = normalize_learned_reorder_state_dict(state_dict)

    input_dim = int(state_dict["layer1.weight"].shape[1])
    hidden_dim = int(state_dict["layer1.weight"].shape[0])
    num_classes = int(state_dict["output.weight"].shape[0])

    resolved_metadata_path = resolve_reorder_metadata_path(
        model_path,
        num_classes,
        metadata_path=metadata_path,
        domain=domain,
    )
    metadata = _load_json(resolved_metadata_path)
    metadata_num_classes = _metadata_num_classes(metadata)
    if metadata_num_classes is not None and metadata_num_classes != num_classes:
        metadata = None
        resolved_metadata_path = None
    resolved_domain = _infer_reorder_domain(model_path, num_classes, metadata, domain)
    present_class_indices = list(range(num_classes))
    if metadata is not None and isinstance(metadata.get("present_class_indices"), list):
        present_class_indices = [int(idx) for idx in metadata["present_class_indices"]]

    resolved_name = model_name or f"{resolved_domain}_learned_reorder"

    model = LearnedReorderMLP(input_dim=input_dim, hidden_dim=hidden_dim, num_classes=num_classes)
    model.load_state_dict(state_dict)

    weights = {
        "layer1_weight": model.layer1.weight.detach().cpu().numpy().astype(np.float32),
        "layer1_bias": model.layer1.bias.detach().cpu().numpy().astype(np.float32),
        "layer2_weight": model.gate.weight.detach().cpu().numpy().astype(np.float32),
        "layer2_bias": model.gate.bias.detach().cpu().numpy().astype(np.float32),
        "layer3_weight": model.hidden.weight.detach().cpu().numpy().astype(np.float32),
        "layer3_bias": model.hidden.bias.detach().cpu().numpy().astype(np.float32),
        "layer4_weight": model.output.weight.detach().cpu().numpy().astype(np.float32),
        "layer4_bias": model.output.bias.detach().cpu().numpy().astype(np.float32),
    }

    weights_path = output_dir / f"{resolved_name}_weights.npz"
    np.savez(weights_path, **weights)

    rust_dir = export_rust_reorder_artifacts(
        weights, present_class_indices, output_dir, resolved_domain
    )

    exported_metadata = dict(metadata or {})
    exported_metadata.update(
        {
            "domain": resolved_domain,
            "input_dim": input_dim,
            "hidden_dim": hidden_dim,
            "num_classes": num_classes,
            "present_class_indices": present_class_indices,
            "source_checkpoint": str(model_path),
        }
    )
    if resolved_metadata_path is not None:
        exported_metadata["source_metadata"] = str(resolved_metadata_path)

    metadata_out = output_dir / f"{resolved_name}_metadata.json"
    with metadata_out.open("w") as handle:
        json.dump(exported_metadata, handle, indent=2)

    print(f"Exported learned-reorder weights to {weights_path}")
    print(f"Exported learned-reorder metadata to {metadata_out}")
    print(f"Exported Rust runtime artifacts to {rust_dir}")

    return {
        "weights": weights_path,
        "metadata": metadata_out,
        "rust_dir": rust_dir,
    }


def export_generic_checkpoint(
    model_path: Path,
    output_dir: Path,
    model_name: str | None = None,
) -> dict[str, Path]:
    state_dict = load_checkpoint_state_dict(model_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    resolved_name = model_name or model_path.stem
    weights = {}
    for key, tensor in state_dict.items():
        safe_key = key.replace(".", "_")
        weights[safe_key] = tensor.detach().cpu().numpy().astype(np.float32)

    weights_path = output_dir / f"{resolved_name}_weights.npz"
    np.savez(weights_path, **weights)

    metadata = {
        "model_name": resolved_name,
        "num_parameters": sum(t.numel() for t in state_dict.values()),
        "layer_shapes": {k: list(v.shape) for k, v in state_dict.items()},
        "source_checkpoint": str(model_path),
    }
    metadata_path = output_dir / f"{resolved_name}_metadata.json"
    with metadata_path.open("w") as handle:
        json.dump(metadata, handle, indent=2)

    print(f"Saved weights to {weights_path}")
    print(f"Saved metadata to {metadata_path}")

    return {
        "weights": weights_path,
        "metadata": metadata_path,
    }


def export_checkpoint(
    model_path: Path,
    output_dir: Path,
    model_name: str | None = None,
    model_kind: str = "auto",
    metadata_path: Path | None = None,
    domain: str | None = None,
) -> dict[str, Path]:
    state_dict = load_checkpoint_state_dict(model_path)
    normalized_kind = model_kind.strip().lower().replace("_", "-")
    if normalized_kind not in {"auto", "generic", "learned-reorder"}:
        raise ValueError(f"Unsupported model kind: {model_kind}")

    if normalized_kind == "auto":
        normalized_kind = (
            "learned-reorder" if is_learned_reorder_state_dict(state_dict) else "generic"
        )

    if normalized_kind == "learned-reorder":
        return export_learned_reorder_checkpoint(
            model_path,
            output_dir,
            model_name=model_name,
            metadata_path=metadata_path,
            domain=domain,
        )

    return export_generic_checkpoint(model_path, output_dir, model_name=model_name)


def export_knn_bootstrap(
    predictor: "KNNBytePredictor",
    output_dir: Path,
    artifact_name: str = "knn_bootstrap",
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)

    feature_dim = int(predictor.feature_dim)
    points = (
        np.stack(predictor.vp_tree.points).astype(np.float32)
        if predictor.vp_tree.points
        else np.zeros((0, feature_dim), dtype=np.float32)
    )
    labels = np.asarray(predictor.byte_labels, dtype=np.uint8)

    if points.shape[0] != labels.shape[0]:
        raise ValueError(
            f"KNN bootstrap points/labels mismatch: {points.shape[0]} vs {labels.shape[0]}"
        )

    binary_path = output_dir / f"{artifact_name}.bin"
    with binary_path.open("wb") as handle:
        handle.write(KNN_BOOTSTRAP_MAGIC)
        handle.write(struct.pack("<I", BOOTSTRAP_VERSION))
        handle.write(struct.pack("<I", feature_dim))
        handle.write(struct.pack("<I", int(points.shape[0])))
        handle.write(struct.pack("<I", int(predictor.window_size)))
        handle.write(struct.pack("<I", int(predictor.k)))
        handle.write(struct.pack("<B", int(bool(predictor.adaptive_k))))
        handle.write(struct.pack("<I", int(predictor.min_k)))
        handle.write(struct.pack("<I", int(predictor.max_k)))
        handle.write(struct.pack("<f", float(predictor.epsilon)))
        handle.write(points.reshape(-1).tobytes(order="C"))
        handle.write(labels.tobytes(order="C"))

    label_hist = np.bincount(labels.astype(np.int64), minlength=256).tolist()
    metadata_doc: dict[str, Any] = {
        "artifact_name": artifact_name,
        "format": "knn-bootstrap-v1",
        "feature_dim": feature_dim,
        "num_points": int(points.shape[0]),
        "window_size": int(predictor.window_size),
        "k": int(predictor.k),
        "adaptive_k": bool(predictor.adaptive_k),
        "min_k": int(predictor.min_k),
        "max_k": int(predictor.max_k),
        "epsilon": float(predictor.epsilon),
        "binary_path": binary_path.name,
        "label_histogram": label_hist,
    }
    if metadata is not None:
        metadata_doc.update(dict(metadata))

    metadata_path = output_dir / f"{artifact_name}_metadata.json"
    with metadata_path.open("w") as handle:
        json.dump(metadata_doc, handle, indent=2)

    return {
        "binary": binary_path,
        "metadata": metadata_path,
    }


def _flatten_mondrian_tree(tree: Any) -> list[dict[str, Any]]:
    nodes: list[dict[str, Any]] = []

    def visit(node: Any) -> int:
        index = len(nodes)
        nodes.append({})
        left_index = visit(node.left) if node.left is not None else -1
        right_index = visit(node.right) if node.right is not None else -1
        nodes[index] = {
            "split_dim": int(node.split_dim),
            "split_value": float(node.split_value),
            "left": left_index,
            "right": right_index,
            "n_samples": int(node.n_samples),
            "depth": int(node.depth),
            "min_bounds": np.asarray(node.min_bounds, dtype=np.float32),
            "max_bounds": np.asarray(node.max_bounds, dtype=np.float32),
            "counts": np.asarray(node.counts, dtype=np.int64),
        }
        return index

    visit(tree.root)
    return nodes


def export_mondrian_bootstrap(
    forest: "PythonMondrianForest",
    output_dir: Path,
    artifact_name: str = "mondrian_bootstrap",
    rng_seed: int = 0,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)

    binary_path = output_dir / f"{artifact_name}.bin"
    with binary_path.open("wb") as handle:
        handle.write(MONDRIAN_BOOTSTRAP_MAGIC)
        handle.write(struct.pack("<I", BOOTSTRAP_VERSION))
        handle.write(struct.pack("<I", int(forest.n_trees)))
        handle.write(struct.pack("<I", int(forest.n_classes)))
        handle.write(struct.pack("<I", int(forest.feature_dim)))
        handle.write(struct.pack("<f", float(forest.trees[0].discount_param)))
        handle.write(struct.pack("<i", int(forest.trees[0].max_depth)))
        handle.write(struct.pack("<f", float(forest.drift_threshold)))
        handle.write(struct.pack("<f", float(forest.ema_alpha)))
        handle.write(struct.pack("<I", int(forest.min_samples_before_drift)))
        handle.write(struct.pack("<f", float(forest.error_ema)))
        handle.write(struct.pack("<Q", int(forest.total_samples)))
        handle.write(struct.pack("<B", int(bool(forest.drift_detected))))
        handle.write(struct.pack("<Q", int(rng_seed)))

        for tree in forest.trees:
            flat_nodes = _flatten_mondrian_tree(tree)
            handle.write(struct.pack("<q", int(tree.stats.n_samples)))
            handle.write(struct.pack("<i", int(tree.count_nodes())))
            handle.write(struct.pack("<I", int(len(flat_nodes))))
            for node in flat_nodes:
                handle.write(struct.pack("<i", int(node["split_dim"])))
                handle.write(struct.pack("<f", float(node["split_value"])))
                handle.write(struct.pack("<i", int(node["left"])))
                handle.write(struct.pack("<i", int(node["right"])))
                handle.write(struct.pack("<q", int(node["n_samples"])))
                handle.write(struct.pack("<i", int(node["depth"])))
                handle.write(np.asarray(node["min_bounds"], dtype=np.float32).tobytes(order="C"))
                handle.write(np.asarray(node["max_bounds"], dtype=np.float32).tobytes(order="C"))
                handle.write(np.asarray(node["counts"], dtype=np.int64).tobytes(order="C"))

    metadata_doc: dict[str, Any] = {
        "artifact_name": artifact_name,
        "format": "mondrian-bootstrap-v1",
        "n_trees": int(forest.n_trees),
        "n_classes": int(forest.n_classes),
        "feature_dim": int(forest.feature_dim),
        "discount_param": float(forest.trees[0].discount_param),
        "max_depth": int(forest.trees[0].max_depth),
        "drift_threshold": float(forest.drift_threshold),
        "ema_alpha": float(forest.ema_alpha),
        "min_samples_before_drift": int(forest.min_samples_before_drift),
        "error_ema": float(forest.error_ema),
        "total_samples": int(forest.total_samples),
        "drift_detected": bool(forest.drift_detected),
        "rng_seed": int(rng_seed),
        "binary_path": binary_path.name,
        "node_counts": [int(tree.count_nodes()) for tree in forest.trees],
    }
    if metadata is not None:
        metadata_doc.update(dict(metadata))

    metadata_path = output_dir / f"{artifact_name}_metadata.json"
    with metadata_path.open("w") as handle:
        json.dump(metadata_doc, handle, indent=2)

    return {
        "binary": binary_path,
        "metadata": metadata_path,
    }


def export_to_rust_array(tensor: torch.Tensor) -> NDArray[np.float32]:
    """Convert PyTorch tensor to numpy array for Rust."""
    return tensor.detach().cpu().numpy().astype(np.float32)


def create_maml_checkpoint(
    models: dict[str, nn.Module],
    output_path: Path,
) -> None:
    """Create a single MAML checkpoint file containing all weights.

    This creates the maml_init.bin file that the Rust binary loads
    at startup to initialize models for fast cold-start.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    all_weights = []
    offsets = {}

    offset = 0
    for name, model in sorted(models.items()):
        state_dict = model.state_dict()

        for param_name in sorted(state_dict.keys()):
            param = state_dict[param_name]
            data = param.data.cpu().numpy().astype(np.float32).flatten()

            offsets[name + "." + param_name] = (offset, len(data))
            all_weights.extend(data)
            offset += len(data)

    header = np.array([len(models), len(all_weights)], dtype=np.int32)
    offsets_array = np.array([o[0] for o in offsets.values()], dtype=np.int64)

    lengths_array = np.array([o[1] for o in offsets.values()], dtype=np.int64)

    with open(output_path, "wb") as f:
        header.tofile(f)
        offsets_array.tofile(f)
        lengths_array.tofile(f)
        np.array(all_weights, dtype=np.float32).tofile(f)

    print(f"Created MAML checkpoint at {output_path}")
    print(f"  Total parameters: {len(offsets)}")
    print(f"  Total weights: {len(all_weights)}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Export model weights")
    parser.add_argument(
        "--model-path",
        type=Path,
        required=True,
        help="Path to trained model checkpoint",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./weights"),
        help="Output directory for weight files",
    )
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Output file prefix (defaults to the checkpoint stem, or domain_learned_reorder for learned reorder)",
    )
    parser.add_argument(
        "--model-kind",
        type=str,
        default="auto",
        choices=("auto", "generic", "learned-reorder"),
        help="Export mode; learned-reorder also emits Rust runtime bins",
    )
    parser.add_argument(
        "--metadata-path",
        type=Path,
        default=None,
        help="Optional learned-reorder metadata JSON with present_class_indices",
    )
    parser.add_argument(
        "--domain",
        type=str,
        default=None,
        help="Optional learned-reorder domain override: text or image",
    )

    args = parser.parse_args()
    export_checkpoint(
        args.model_path,
        args.output_dir,
        model_name=args.name,
        model_kind=args.model_kind,
        metadata_path=args.metadata_path,
        domain=args.domain,
    )
