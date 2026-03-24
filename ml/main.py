"""NEXUS-COMPRESS ML Training Infrastructure.

This module provides training and evaluation tools for the ML/DL models
used in the compression system.

Available commands:
- train-reorder: Train transform policy MLP
- train-bpe: Train BPE merge tables
- train-maml: Train MAML meta-learning
- export: Export weights to Rust format
- evaluate: Evaluate compression performance
"""

import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
import typer
from tqdm import tqdm

from ml.features import extract_features, features_to_vector
from ml.models import LearnedReorderMLP
from ml.sampler import SKIP_TRAINING_ARTIFACT_SUFFIXES, corpus_file_is_candidate

_REORDER_CORPUS_SKIP_SUFFIXES = frozenset({".bin", ".pt", ".pth", ".pyc", ".so", ".dll"})

if TYPE_CHECKING:
    from numpy.typing import NDArray

app = typer.Typer(help="NEXUS-COMPRESS ML Training Infrastructure")


@app.command()
def train_reorder(
    corpus_dir: Path = typer.Option(..., "--corpus-dir", "-c", help="Directory with corpus files"),
    output_dir: Path = typer.Option(Path("./weights"), "--output-dir", "-o", help="Output directory"),
    epochs: int = typer.Option(100, "--epochs", "-e", help="Training epochs"),
    batch_size: int = typer.Option(64, "--batch-size", "-b", help="Batch size"),
    hidden_dim: int = typer.Option(64, "--hidden-dim", help="Hidden layer dimension"),
    learning_rate: float = typer.Option(0.001, "--lr", help="Learning rate"),
) -> None:
    """Train the transform policy MLP on corpus data."""
    corpus_files = sorted(corpus_dir.rglob("*"))
    corpus_files = [
        f for f in corpus_files if corpus_file_is_candidate(f, _REORDER_CORPUS_SKIP_SUFFIXES)
    ]

    if not corpus_files:
        typer.echo(f"No corpus files found in {corpus_dir}", err=True)
        raise typer.Exit(1)

    typer.echo(f"Loading {len(corpus_files)} corpus files...")

    all_data = bytearray()
    for path in tqdm(corpus_files, desc="Reading files"):
        try:
            all_data.extend(path.read_bytes())
        except Exception as e:
            typer.echo(f"Warning: Could not read {path}: {e}", err=True)

    typer.echo(f"Total corpus size: {len(all_data):,} bytes")

    chunk_size = 4096
    chunks = []
    for i in range(0, len(all_data), chunk_size):
        chunk = bytes(all_data[i : i + chunk_size])
        if len(chunk) >= 64:
            chunks.append(chunk)

    typer.echo(f"Created {len(chunks)} training chunks")

    features_list = []
    labels_list = []

    for chunk in tqdm(chunks, desc="Extracting features"):
        feat = extract_features(chunk)
        vec = features_to_vector(feat)
        features_list.append(vec)

        labels = _get_optimal_transforms(feat)
        labels_list.append(labels)

    features = torch.tensor(np.stack(features_list), dtype=torch.float32)
    labels = torch.tensor(np.stack(labels_list), dtype=torch.float32)

    typer.echo(f"Features shape: {features.shape}")
    typer.echo(f"Labels shape: {labels.shape}")

    model = LearnedReorderMLP(input_dim=32, hidden_dim=hidden_dim, num_actions=8)

    criterion = torch.nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    model.train()
    for epoch in tqdm(range(epochs), desc="Training"):
        perm = torch.randperm(len(features))
        total_loss = 0.0
        num_batches = 0

        for i in range(0, len(features), batch_size):
            idx = perm[i : i + batch_size]
            batch_features = features[idx]
            batch_labels = labels[idx]

            optimizer.zero_grad()
            outputs = model(batch_features)
            loss = criterion(outputs, batch_labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        if (epoch + 1) % 10 == 0:
            avg_loss = total_loss / num_batches
            typer.echo(f"Epoch {epoch + 1}/{epochs}, Loss: {avg_loss:.4f}")

    output_dir.mkdir(parents=True, exist_ok=True)

    model_path = output_dir / "learned_reorder.pt"
    torch.save(model.state_dict(), model_path)
    typer.echo(f"Saved model to {model_path}")

    _export_weights(model, output_dir)

    metadata = {
        "input_dim": 32,
        "hidden_dim": hidden_dim,
        "num_actions": 8,
        "action_names": ["bwt", "mtf", "rle", "delta1", "delta2", "deltaxor", "repair", "bpe"],
        "epochs": epochs,
        "training_chunks": len(chunks),
    }
    metadata_path = output_dir / "learned_reorder_metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    typer.echo(f"Saved metadata to {metadata_path}")


def _get_optimal_transforms(features: dict) -> list[float]:
    """Determine optimal transforms based on block features."""
    actions = [0.0] * 8

    if features["text_ratio"] > 0.9:
        actions[0] = 1.0
        actions[1] = 1.0
        if features["run_density"] > 0.3:
            actions[2] = 1.0
        if features["entropy"] < 6.0:
            actions[7] = 1.0

    elif features["text_ratio"] < 0.3:
        if features["bwt_benefit_estimate"] > 0.3:
            actions[0] = 1.0
            actions[1] = 1.0
            if features["run_density"] > 0.4:
                actions[2] = 1.0
        if features["repetition_ratio"] > 0.3:
            actions[6] = 1.0

    else:
        if features["bwt_benefit_estimate"] > 0.2:
            actions[0] = 1.0
            actions[1] = 1.0
        if features["run_density"] > 0.4:
            actions[2] = 1.0

    return actions


def _export_weights(model: torch.nn.Module, output_dir: Path) -> None:
    """Export model weights in Rust-compatible format."""
    state = model.state_dict()

    weights_path = output_dir / "learned_reorder_weights.npz"
    np.savez(
        weights_path,
        layer1_weight=state["layer1.weight"].numpy(),
        layer1_bias=state["layer1.bias"].numpy(),
        layer2_weight=state["layer2.weight"].numpy(),
        layer2_bias=state["layer2.bias"].numpy(),
    )
    typer.echo(f"Saved weights to {weights_path}")


@app.command()
def train_bpe(
    corpus_dir: Path = typer.Option(..., "--corpus-dir", "-c", help="Directory with corpus files"),
    output_file: Path = typer.Option(Path("./weights/bpe_merges.bin"), "--output", "-o", help="Output file"),
    num_merges: int = typer.Option(256, "--num-merges", "-n", help="Maximum merge operations"),
    min_freq: int = typer.Option(3, "--min-freq", "-m", help="Minimum frequency for merge"),
) -> None:
    """Train BPE merge tables on corpus."""
    from collections import Counter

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
    output_dir: Path = typer.Option(Path("./weights"), "--output-dir", "-o", help="Output directory"),
    model_name: str = typer.Option(..., "--name", "-n", help="Model name prefix"),
) -> None:
    """Export PyTorch weights to Rust-compatible format."""
    checkpoint = torch.load(input_file, map_location="cpu")

    if hasattr(checkpoint, "state_dict"):
        state_dict = checkpoint.state_dict()
    else:
        state_dict = checkpoint

    output_dir.mkdir(parents=True, exist_ok=True)

    weights = {}
    for key, tensor in state_dict.items():
        safe_key = key.replace(".", "_")
        weights[safe_key] = tensor.numpy()

    weights_path = output_dir / f"{model_name}_weights.npz"
    np.savez(weights_path, **weights)
    typer.echo(f"Saved weights to {weights_path}")

    metadata = {
        "model_name": model_name,
        "num_parameters": sum(t.numel() for t in state_dict.values()),
        "layer_shapes": {k: list(v.shape) for k, v in state_dict.items()},
    }
    metadata_path = output_dir / f"{model_name}_metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    typer.echo(f"Saved metadata to {metadata_path}")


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


if __name__ == "__main__":
    app()
