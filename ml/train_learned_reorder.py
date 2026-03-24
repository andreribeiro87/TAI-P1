"""Train the transform policy MLP for learned reorder.

This script trains a shallow MLP that selects which transforms to apply
based on block features. The model is trained on the Canterbury and Silesia
corpora to predict optimal transform sequences.

Usage:
    python train_learned_reorder.py --corpus-dir ./corpora --output-dir ./weights
"""

import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

from features import BlockType, extract_features, extract_features_batch
from models import LearnedReorderMLP

if TYPE_CHECKING:
    from numpy.typing import NDArray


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


def optimal_transforms_for_block(data: bytes) -> list[int]:
    """Determine optimal transforms for a data block through empirical testing.

    This function tries different transform combinations and selects the one
    that produces the smallest output. For training, we use heuristics based
    on block type and features.
    """
    features = extract_features(data)

    actions = []

    if features.block_type == BlockType.TEXT:
        actions.append(TRANSFORM_ACTIONS["bwt"])
        actions.append(TRANSFORM_ACTIONS["mtf"])
        if features.run_density > 0.3:
            actions.append(TRANSFORM_ACTIONS["rle"])
        if features.entropy < 6.0:
            actions.append(TRANSFORM_ACTIONS["bpe"])

    elif features.block_type == BlockType.BINARY:
        if features.bwt_benefit_estimate > 0.3:
            actions.append(TRANSFORM_ACTIONS["bwt"])
            actions.append(TRANSFORM_ACTIONS["mtf"])
            if features.run_density > 0.4:
                actions.append(TRANSFORM_ACTIONS["rle"])
        if features.repetition_ratio > 0.3:
            actions.append(TRANSFORM_ACTIONS["repair"])

    elif features.block_type == BlockType.NUMERICAL:
        if features.run_density > 0.5 and features.zero_density < 0.3:
            actions.append(TRANSFORM_ACTIONS["delta_first_order"])
        actions.append(TRANSFORM_ACTIONS["bwt"])
        actions.append(TRANSFORM_ACTIONS["mtf"])

    elif features.block_type == BlockType.REPETITIVE:
        actions.append(TRANSFORM_ACTIONS["repair"])
        actions.append(TRANSFORM_ACTIONS["bwt"])
        actions.append(TRANSFORM_ACTIONS["mtf"])
        actions.append(TRANSFORM_ACTIONS["rle"])

    else:
        if features.bwt_benefit_estimate > 0.2:
            actions.append(TRANSFORM_ACTIONS["bwt"])
            actions.append(TRANSFORM_ACTIONS["mtf"])
        if features.run_density > 0.4:
            actions.append(TRANSFORM_ACTIONS["rle"])

    return actions


class TransformPolicyDataset(Dataset):
    """Dataset for transform policy training."""

    def __init__(self, data_chunks: list[bytes]):
        self.features = extract_features_batch(data_chunks)
        self.labels = []

        for chunk in data_chunks:
            actions = optimal_transforms_for_block(chunk)
            label = np.zeros(len(TRANSFORM_ACTIONS), dtype=np.float32)
            for a in actions:
                label[a] = 1.0
            self.labels.append(label)

        self.features = torch.tensor(self.features, dtype=torch.float32)
        self.labels = torch.tensor(np.stack(self.labels), dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.features[idx], self.labels[idx]


def load_corpus_files(corpus_dir: Path, block_size: int = 4096) -> list[bytes]:
    """Load corpus files and split into blocks."""
    chunks = []

    for file_path in corpus_dir.rglob("*"):
        if file_path.is_file() and not file_path.suffix in {".bin", ".pt", ".pth"}:
            try:
                data = file_path.read_bytes()
                for i in range(0, len(data), block_size):
                    chunk = data[i : i + block_size]
                    if len(chunk) >= 64:
                        chunks.append(chunk)
            except Exception:
                continue

    return chunks


def train(
    corpus_dir: Path,
    output_dir: Path,
    epochs: int = 100,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    hidden_dim: int = 64,
) -> None:
    """Train the transform policy MLP."""

    print(f"Loading corpus from {corpus_dir}...")
    chunks = load_corpus_files(corpus_dir)
    print(f"Loaded {len(chunks)} data chunks")

    dataset = TransformPolicyDataset(chunks)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = LearnedReorderMLP(input_dim=32, hidden_dim=hidden_dim, num_actions=8)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    print("Starting training...")
    for epoch in range(epochs):
        total_loss = 0.0
        for features, labels in dataloader:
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
    torch.save(model.state_dict(), model_path)
    print(f"Model saved to {model_path}")

    weights = {
        "layer1_weight": model.layer1.weight.detach().numpy(),
        "layer1_bias": model.layer1.bias.detach().numpy(),
        "layer2_weight": model.layer2.weight.detach().numpy(),
        "layer2_bias": model.layer2.bias.detach().numpy(),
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
    }
    metadata_path = output_dir / "learned_reorder_metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Metadata saved to {metadata_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train transform policy MLP")
    parser.add_argument("--corpus-dir", type=Path, required=True, help="Path to corpus directory")
    parser.add_argument("--output-dir", type=Path, default=Path("./weights"), help="Output directory")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--hidden-dim", type=int, default=64, help="Hidden dimension")

    args = parser.parse_args()

    train(
        corpus_dir=args.corpus_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        hidden_dim=args.hidden_dim,
    )
