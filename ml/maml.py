"""MAML (Model-Agnostic Meta-Learning) for fast cold-start adaptation.

This module implements MAML meta-training for the neural models in
NEXUS-COMPRESS. The goal is to find initial weights such that a few
gradient steps on any new file type quickly minimize compression loss.

The meta-trained weights address the cold-start problem where PAQ-style
compressors take many kilobytes to converge to good predictions.

Meta-trained components:
- Mamba3: Selective gate projections B, C
- RWKV: Per-channel time-decay vectors w
- Gated MLP Mixer: All weights W1, Wg, W2
- Neural APM: All weights

Usage:
    python -m maml train --corpus-dir ./corpora --output-dir ./weights
    python -m maml export --checkpoint ./weights/maml_checkpoint.pt --output ./maml_init.bin
"""

from __future__ import annotations

import copy
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from tqdm import tqdm

from ml.sampler import (
    SKIP_TRAINING_ARTIFACT_SUFFIXES,
    corpus_file_is_candidate,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray
    from torch import Tensor

_MAML_CORPUS_SKIP_SUFFIXES = frozenset({".bin", ".pt", ".pth", ".json", ".npz"})


def _gil_enabled() -> bool:
    fn = getattr(sys, "_is_gil_enabled", None)
    if fn is None:
        return True
    return bool(fn())


def _effective_parallel_mode(mode: str) -> str:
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


def generate_model_name(
    inner_lr: float,
    outer_lr: float,
    inner_steps: int,
    meta_batch_size: int,
) -> str:
    parts = [
        "maml",
        f"ilr-{inner_lr:g}".replace(".", "p"),
        f"olr-{outer_lr:g}".replace(".", "p"),
        f"steps-{inner_steps}",
        f"mb-{meta_batch_size}",
    ]
    return "_".join(parts)


try:
    import wandb

    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False


@dataclass
class MetaDatasetConfig:
    """Configuration for meta-dataset construction."""

    domains: list[str] = field(
        default_factory=lambda: [
            "text/english",
            "text/code",
            "binary/elf",
            "structured/xml",
            "structured/json",
            "scientific/numeric",
            "compressed/archive",
        ]
    )
    support_size: int = 4096
    query_size: int = 4096
    num_episodes: int = 1000


@dataclass
class MAMLConfig:
    """Configuration for MAML training."""

    inner_lr: float = 1e-3
    outer_lr: float = 1e-4
    inner_steps: int = 5
    meta_batch_size: int = 4
    num_epochs: int = 100
    grad_clip: float = 1.0
    first_order: bool = False


class BytePredictionModel(Protocol):
    """Protocol for byte prediction models."""

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass returning logits over 256 bytes."""
        ...

    def parameters(self) -> list[Tensor]:
        """Return model parameters."""
        ...


class CompressionLoss(nn.Module):
    """Compression loss (cross-entropy) for byte prediction."""

    def __init__(self) -> None:
        super().__init__()
        self.ce_loss = nn.CrossEntropyLoss(reduction="mean")

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        """Compute compression loss.

        Args:
            logits: Predicted logits (batch, 256) or (batch, seq, 256)
            targets: True byte values (batch,) or (batch, seq)

        Returns:
            Scalar loss tensor
        """
        if logits.dim() == 3:
            batch_size, seq_len, vocab_size = logits.shape
            logits = logits.reshape(batch_size * seq_len, vocab_size)
            targets = targets.reshape(batch_size * seq_len)

        return self.ce_loss(logits, targets)


def compute_bits_per_byte(loss: float) -> float:
    """Convert cross-entropy loss to bits per byte."""
    return loss / np.log(2)


class MAMLTrainer:
    """MAML trainer for compression models.

    Implements Model-Agnostic Meta-Learning for fast adaptation to
    new file types. The meta-learned initialization allows models
    to achieve good compression within the first few hundred bytes.
    """

    def __init__(
        self,
        model: nn.Module,
        config: MAMLConfig,
        device: torch.device | None = None,
    ) -> None:
        self.model = model
        self.config = config
        self.device = device or torch.device("cpu")

        self.loss_fn = CompressionLoss()
        self.outer_optimizer = Adam(self.model.parameters(), lr=config.outer_lr)

        self.meta_losses: list[float] = []
        self.inner_losses: list[float] = []

    def _inner_loop(
        self,
        support_data: Tensor,
        support_targets: Tensor,
        model_copy: nn.Module,
    ) -> nn.Module:
        """Run inner loop adaptation on support set.

        Args:
            support_data: Support set input data
            support_targets: Support set targets
            model_copy: Copy of model to adapt

        Returns:
            Adapted model
        """
        model_copy.train()
        inner_optimizer = Adam(model_copy.parameters(), lr=self.config.inner_lr)

        for _ in range(self.config.inner_steps):
            inner_optimizer.zero_grad()

            support_data = support_data.to(self.device)
            support_targets = support_targets.to(self.device)

            logits = model_copy(support_data)
            loss = self.loss_fn(logits, support_targets)

            loss.backward()

            if self.config.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    model_copy.parameters(),
                    self.config.grad_clip,
                )

            inner_optimizer.step()

        return model_copy

    def _compute_meta_loss(
        self,
        query_data: Tensor,
        query_targets: Tensor,
        adapted_model: nn.Module,
    ) -> Tensor:
        """Compute meta-loss on query set."""
        adapted_model.eval()
        query_data = query_data.to(self.device)
        query_targets = query_targets.to(self.device)

        with torch.set_grad_enabled(not self.config.first_order):
            logits = adapted_model(query_data)
            loss = self.loss_fn(logits, query_targets)

        return loss

    def meta_train_step(
        self,
        batch: list[tuple[Tensor, Tensor, Tensor, Tensor]],
    ) -> float:
        """Perform one meta-training step.

        Args:
            batch: List of (support_data, support_targets, query_data, query_targets)

        Returns:
            Average meta-loss for the batch
        """
        self.outer_optimizer.zero_grad()

        meta_loss = 0.0

        for support_data, support_targets, query_data, query_targets in batch:
            model_copy = copy.deepcopy(self.model)

            adapted_model = self._inner_loop(
                support_data,
                support_targets,
                model_copy,
            )

            task_loss = self._compute_meta_loss(
                query_data,
                query_targets,
                adapted_model,
            )

            if not self.config.first_order:
                task_loss.backward()

            meta_loss += task_loss.item()

        meta_loss /= len(batch)

        if self.config.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config.grad_clip,
            )

        self.outer_optimizer.step()

        self.meta_losses.append(meta_loss)

        return meta_loss

    def fit(
        self,
        episodes: list[tuple[Tensor, Tensor, Tensor, Tensor]],
        num_epochs: int | None = None,
        meta_batch_size: int | None = None,
        validation_episodes: list[tuple[Tensor, Tensor, Tensor, Tensor]] | None = None,
        log_interval: int = 10,
        use_wandb: bool = False,
        model_base_name: str = "",
    ) -> dict[str, list[float]]:
        """Full MAML training loop.

        Args:
            episodes: List of (support_data, support_targets, query_data, query_targets)
            num_epochs: Override config num_epochs
            meta_batch_size: Override config meta_batch_size
            validation_episodes: Optional validation episodes
            log_interval: Log every N epochs
            use_wandb: Whether to log to W&B
            model_base_name: Base name for model files

        Returns:
            Training history dictionary
        """
        num_epochs = num_epochs or self.config.num_epochs
        meta_batch_size = meta_batch_size or self.config.meta_batch_size

        history = {
            "train_loss": [],
            "val_loss": [],
        }

        for epoch in tqdm(range(num_epochs), desc="MAML Training", unit="epoch"):
            epoch_losses = []

            indices = np.random.permutation(len(episodes))

            for i in range(0, len(episodes), meta_batch_size):
                batch_indices = indices[i : i + meta_batch_size]
                batch = [episodes[j] for j in batch_indices]

                loss = self.meta_train_step(batch)
                epoch_losses.append(loss)

            avg_loss = np.mean(epoch_losses)
            history["train_loss"].append(avg_loss)

            val_loss = None
            if validation_episodes and (epoch + 1) % log_interval == 0:
                val_loss = self.evaluate(validation_episodes)
                history["val_loss"].append(val_loss)

            if (epoch + 1) % log_interval == 0:
                log_msg = (
                    f"Epoch {epoch + 1}/{num_epochs}: "
                    f"train_loss={avg_loss:.4f} ({compute_bits_per_byte(avg_loss):.2f} bpb)"
                )
                if val_loss is not None:
                    log_msg += (
                        f", val_loss={val_loss:.4f} ({compute_bits_per_byte(val_loss):.2f} bpb)"
                    )
                print(log_msg)

                if use_wandb:
                    wandb.log(
                        {
                            "epoch": epoch + 1,
                            "train_loss": avg_loss,
                            "train_bpb": compute_bits_per_byte(avg_loss),
                            "val_loss": val_loss,
                            "val_bpb": compute_bits_per_byte(val_loss) if val_loss else None,
                        }
                    )

        return history

    def evaluate(
        self,
        episodes: list[tuple[Tensor, Tensor, Tensor, Tensor]],
    ) -> float:
        """Evaluate meta-loss on validation episodes."""
        total_loss = 0.0

        for support_data, support_targets, query_data, query_targets in episodes:
            model_copy = copy.deepcopy(self.model)
            adapted_model = self._inner_loop(
                support_data,
                support_targets,
                model_copy,
            )

            query_data = query_data.to(self.device)
            query_targets = query_targets.to(self.device)

            with torch.no_grad():
                logits = adapted_model(query_data)
                loss = self.loss_fn(logits, query_targets)
                total_loss += loss.item()

        return total_loss / len(episodes)


class MAMLCheckpoint:
    """MAML checkpoint manager for saving and loading meta-trained weights.

    Creates the maml_init.bin file that the Rust binary loads at startup
    to initialize models for fast cold-start compression.
    """

    def __init__(self) -> None:
        self.weights: dict[str, NDArray[np.float32]] = {}
        self.metadata: dict[str, int] = {}

    def add_model(
        self,
        name: str,
        model: nn.Module,
    ) -> None:
        """Add model weights to checkpoint."""
        state_dict = model.state_dict()

        for param_name, tensor in state_dict.items():
            key = f"{name}.{param_name}"
            self.weights[key] = tensor.detach().cpu().numpy().astype(np.float32)
            self.metadata[key] = np.prod(self.weights[key].shape)

    def save(self, path: Path) -> None:
        """Save checkpoint to file.

        Format:
        - Header: [num_weights, total_floats]
        - Offsets: int64 array of offsets
        - Lengths: int64 array of lengths
        - Shapes: int64 array of flattened shapes
        - Weights: float32 array of all weights concatenated
        """
        path.parent.mkdir(parents=True, exist_ok=True)

        all_weights = []
        offsets = []
        lengths = []
        shapes = []

        offset = 0
        for key in sorted(self.weights.keys()):
            w = self.weights[key].flatten()
            offsets.append(offset)
            lengths.append(len(w))
            shapes.append(self.weights[key].shape)
            all_weights.extend(w)
            offset += len(w)

        header = np.array([len(self.weights), len(all_weights)], dtype=np.int64)
        offsets_arr = np.array(offsets, dtype=np.int64)
        lengths_arr = np.array(lengths, dtype=np.int64)
        weights_arr = np.array(all_weights, dtype=np.float32)

        with open(path, "wb") as f:
            header.tofile(f)
            offsets_arr.tofile(f)
            lengths_arr.tofile(f)
            weights_arr.tofile(f)

        metadata_path = path.with_suffix(".json")
        metadata = {
            "num_weights": len(self.weights),
            "total_floats": len(all_weights),
            "keys": sorted(self.weights.keys()),
            "shapes": {k: list(self.weights[k].shape) for k in sorted(self.weights.keys())},
        }
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)

        print(f"Saved MAML checkpoint to {path}")
        print(f"  Total parameters: {len(self.weights)}")
        print(f"  Total floats: {len(all_weights)}")

    @classmethod
    def load(cls, path: Path) -> "MAMLCheckpoint":
        """Load checkpoint from file."""
        checkpoint = cls()

        with open(path, "rb") as f:
            header = np.fromfile(f, dtype=np.int64, count=2)
            num_weights, total_floats = header

            offsets = np.fromfile(f, dtype=np.int64, count=num_weights)
            lengths = np.fromfile(f, dtype=np.int64, count=num_weights)
            weights_data = np.fromfile(f, dtype=np.float32, count=total_floats)

        metadata_path = path.with_suffix(".json")
        with open(metadata_path, "r") as f:
            metadata = json.load(f)

        for i, key in enumerate(metadata["keys"]):
            start = offsets[i]
            end = start + lengths[i]
            shape = tuple(metadata["shapes"][key])
            checkpoint.weights[key] = weights_data[start:end].reshape(shape)

        return checkpoint

    def load_into_model(
        self,
        name: str,
        model: nn.Module,
    ) -> None:
        """Load weights into a specific model."""
        state_dict = model.state_dict()

        for param_name in state_dict.keys():
            key = f"{name}.{param_name}"
            if key in self.weights:
                state_dict[param_name] = torch.from_numpy(self.weights[key].copy())

        model.load_state_dict(state_dict)


def create_meta_episode(
    data: bytes,
    support_size: int = 4096,
    query_size: int = 4096,
    seq_len: int = 256,
) -> tuple[Tensor, Tensor, Tensor, Tensor] | None:
    """Create a MAML episode from byte data.

    Args:
        data: Raw byte sequence
        support_size: Number of bytes for support set
        query_size: Number of bytes for query set
        seq_len: Sequence length for each sample

    Returns:
        (support_data, support_targets, query_data, query_targets) or None
    """
    min_size = support_size + query_size + seq_len
    if len(data) < min_size:
        return None

    support_data = []
    support_targets = []
    query_data = []
    query_targets = []

    for i in range(0, support_size - seq_len, seq_len):
        x = torch.tensor(list(data[i : i + seq_len]), dtype=torch.long)
        y = torch.tensor(list(data[i + 1 : i + seq_len + 1]), dtype=torch.long)
        support_data.append(x)
        support_targets.append(y)

    for i in range(support_size, support_size + query_size - seq_len, seq_len):
        x = torch.tensor(list(data[i : i + seq_len]), dtype=torch.long)
        y = torch.tensor(list(data[i + 1 : i + seq_len + 1]), dtype=torch.long)
        query_data.append(x)
        query_targets.append(y)

    if not support_data or not query_data:
        return None

    return (
        torch.stack(support_data),
        torch.stack(support_targets),
        torch.stack(query_data),
        torch.stack(query_targets),
    )


def _read_file(p: Path) -> bytes | None:
    try:
        return p.read_bytes()
    except Exception:
        return None


def load_meta_episodes(
    corpus_dir: Path,
    config: MetaDatasetConfig,
    max_files_per_domain: int = 10,
    io_workers: int | None = None,
    parallel_mode: str = "auto",
) -> list[tuple[Tensor, Tensor, Tensor, Tensor]]:
    """Load meta-training episodes from corpus directory with parallel I/O."""
    print(f"Loading episodes from {corpus_dir}...")

    files = []
    for file_path in corpus_dir.rglob("*"):
        if corpus_file_is_candidate(file_path, _MAML_CORPUS_SKIP_SUFFIXES):
            files.append(file_path)

    if not files:
        return []

    if io_workers is None:
        io_workers = _default_parallel_workers(len(files))

    nw = max(1, min(io_workers, len(files)))
    parallel_backend = _effective_parallel_mode(parallel_mode)

    print(f"  Found {len(files)} files, loading with {nw} workers, backend={parallel_backend}")

    if nw <= 1:
        data_list = []
        for fp in tqdm(files, desc="Loading files", unit="file"):
            data = _read_file(fp)
            if data:
                data_list.append(data)
    else:
        chunksize = max(1, len(files) // (nw * 4))
        if parallel_backend == "thread":
            with ThreadPoolExecutor(max_workers=nw) as ex:
                results = list(
                    tqdm(
                        ex.map(_read_file, files, chunksize=chunksize),
                        total=len(files),
                        desc="Loading files",
                        unit="file",
                    )
                )
        else:
            with ProcessPoolExecutor(max_workers=nw) as ex:
                results = list(
                    tqdm(
                        ex.map(_read_file, files, chunksize=chunksize),
                        total=len(files),
                        desc="Loading files",
                        unit="file",
                    )
                )
        data_list = [d for d in results if d]

    print(f"  Loaded {len(data_list)} files, creating episodes...")

    episodes = []
    for data in tqdm(data_list, desc="Creating episodes", unit="file"):
        episode = create_meta_episode(
            data,
            support_size=config.support_size,
            query_size=config.query_size,
        )
        if episode is not None:
            episodes.append(episode)
            if len(episodes) >= config.num_episodes:
                break

    print(f"  Created {len(episodes)} episodes")
    return episodes


def train_maml_for_compression(
    models: dict[str, nn.Module],
    corpus_dir: Path,
    output_dir: Path,
    maml_config: MAMLConfig | None = None,
    dataset_config: MetaDatasetConfig | None = None,
    io_workers: int | None = None,
    parallel_mode: str = "auto",
    wandb_project: str | None = None,
    wandb_run_name: str | None = None,
    log_interval: int = 10,
) -> MAMLCheckpoint:
    """Train MAML for all compression models.

    Args:
        models: Dictionary of model name -> model
        corpus_dir: Path to corpus files
        output_dir: Output directory for checkpoint
        maml_config: MAML training configuration
        dataset_config: Meta-dataset configuration
        io_workers: Parallel workers for I/O
        parallel_mode: auto/thread/process
        wandb_project: W&B project name
        wandb_run_name: W&B run name
        log_interval: Log every N epochs

    Returns:
        MAML checkpoint with meta-trained weights
    """
    maml_config = maml_config or MAMLConfig()
    dataset_config = dataset_config or MetaDatasetConfig()

    output_dir = output_dir / "maml"
    output_dir.mkdir(parents=True, exist_ok=True)

    model_base_name = generate_model_name(
        maml_config.inner_lr,
        maml_config.outer_lr,
        maml_config.inner_steps,
        maml_config.meta_batch_size,
    )
    print(f"Model name base: {model_base_name}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PyTorch device: {device}")
    if device.type == "cuda":
        print(f"  CUDA: {torch.cuda.get_device_name(0)}")

    gil_note = "disabled" if not _gil_enabled() else "enabled"
    print(f"Python GIL: {gil_note} (parallel default: {_effective_parallel_mode(parallel_mode)})")

    use_wandb = wandb_project is not None and WANDB_AVAILABLE
    if use_wandb:
        wandb.init(
            project=wandb_project,
            name=wandb_run_name,
            config={
                "inner_lr": maml_config.inner_lr,
                "outer_lr": maml_config.outer_lr,
                "inner_steps": maml_config.inner_steps,
                "meta_batch_size": maml_config.meta_batch_size,
                "num_epochs": maml_config.num_epochs,
                "model_base_name": model_base_name,
            },
        )
    elif wandb_project is not None and not WANDB_AVAILABLE:
        print("Warning: wandb requested but not installed. Skipping W&B logging.")

    print(f"\n{'=' * 70}")
    print("LOADING META-EPISODES")
    print(f"{'=' * 70}")
    episodes = load_meta_episodes(
        corpus_dir, dataset_config, io_workers=io_workers, parallel_mode=parallel_mode
    )

    if len(episodes) == 0:
        raise ValueError("No episodes loaded from corpus")

    split_idx = int(0.9 * len(episodes))
    train_episodes = episodes[:split_idx]
    val_episodes = episodes[split_idx:]

    print(f"  Train episodes: {len(train_episodes)}, Val episodes: {len(val_episodes)}")

    checkpoint = MAMLCheckpoint()

    for model_name, model in models.items():
        print(f"\n{'=' * 70}")
        print(f"TRAINING MAML FOR {model_name}")
        print(f"{'=' * 70}")

        model = model.to(device)

        trainer = MAMLTrainer(model, maml_config, device)
        trainer.fit(
            train_episodes,
            validation_episodes=val_episodes,
            log_interval=log_interval,
            use_wandb=use_wandb,
            model_base_name=model_base_name,
        )

        checkpoint.add_model(model_name, model)

    checkpoint.save(output_dir / f"{model_base_name}_init.bin")

    if use_wandb:
        wandb.finish()

    return checkpoint


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="MAML training for compression models")
    parser.add_argument(
        "--corpus-dir",
        type=Path,
        required=True,
        help="Path to corpus directory",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./weights"),
        help="Output directory for checkpoint",
    )
    parser.add_argument(
        "--inner-lr",
        type=float,
        default=1e-3,
        help="Inner loop learning rate",
    )
    parser.add_argument(
        "--outer-lr",
        type=float,
        default=1e-4,
        help="Outer loop learning rate",
    )
    parser.add_argument(
        "--inner-steps",
        type=int,
        default=5,
        help="Number of inner loop steps",
    )
    parser.add_argument(
        "--meta-batch-size",
        type=int,
        default=4,
        help="Meta batch size",
    )
    parser.add_argument(
        "--num-epochs",
        type=int,
        default=100,
        help="Number of meta-training epochs",
    )
    parser.add_argument(
        "--io-workers",
        type=int,
        default=None,
        help="Parallel workers for I/O (default: min(64, CPUs))",
    )
    parser.add_argument(
        "--parallel-mode",
        default="auto",
        help="auto, thread, or process",
    )
    parser.add_argument(
        "--log-interval",
        type=int,
        default=10,
        help="Log every N epochs",
    )
    parser.add_argument(
        "--wandb-project",
        type=str,
        default=None,
        help="Weights & Biases project name",
    )
    parser.add_argument(
        "--wandb-run-name",
        type=str,
        default=None,
        help="Weights & Biases run name",
    )

    args = parser.parse_args()

    from ml.models import GatedMLPMixer, NeuralAPM, RWKVTiny

    models = {
        "gated_mixer": GatedMLPMixer(num_models=14, hidden_dim=64),
        "neural_apm": NeuralAPM(input_dim=8, hidden_dim=16),
        "rwkv": RWKVTiny(vocab_size=256, d_model=128, num_layers=2),
    }

    config = MAMLConfig(
        inner_lr=args.inner_lr,
        outer_lr=args.outer_lr,
        inner_steps=args.inner_steps,
        meta_batch_size=args.meta_batch_size,
        num_epochs=args.num_epochs,
    )

    train_maml_for_compression(
        models=models,
        corpus_dir=args.corpus_dir,
        output_dir=args.output_dir,
        maml_config=config,
        io_workers=args.io_workers,
        parallel_mode=args.parallel_mode,
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run_name,
        log_interval=args.log_interval,
    )
