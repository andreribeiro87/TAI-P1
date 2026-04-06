"""Export model weights to Rust-compatible format.

This module provides utilities to export PyTorch model weights to a format
that can be loaded by the Rust binary at runtime via `include_bytes!` or read from a file.

The weights are exported as as flat binary arrays (bincode format):
compatible with Rust's `Vec<f32>` deserialization.

Usage:
    python export_weights.py --model-path ./models/learned_reorder.pt --output-dir ./weights
"""

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn as nn

if TYPE_CHECKING:
    from numpy.typing import NDArray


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


def export_to_rust_array(tensor: torch.Tensor) -> "NDArray[np.float32]":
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

    args = parser.parse_args()

    checkpoint = torch.load(args.model_path, map_location="cpu")

    if hasattr(checkpoint, "state_dict"):
        model_state = checkpoint.state_dict()
    else:
        model_state = checkpoint

    from models import LearnedReorderMLP

    hidden_dim = int(model_state["layer1.weight"].shape[0])
    output_key = "output.weight" if "output.weight" in model_state else "layer2.weight"
    num_classes = int(model_state[output_key].shape[0])

    model = LearnedReorderMLP(hidden_dim=hidden_dim, num_classes=num_classes)
    model.load_state_dict(model_state)

    export_mlp_weights(model, args.output_dir, prefix="learned_reorder")
