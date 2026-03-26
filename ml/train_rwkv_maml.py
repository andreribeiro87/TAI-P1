#!/usr/bin/env python3
"""MAML meta-training specifically for RWKV time-decay parameters.

This script performs MAML meta-training on RWKV's time-mixing parameters
(time_decay and time_first) for fast cold-start adaptation. The model should
first be pre-trained on next-byte prediction, then this script fine-tunes
the time-decay vectors for rapid adaptation to new file types.

Key: Only time_decay and time_first parameters are updated during compression.
The MAML training finds optimal initialization for these time-decay channels.
"""

from __future__ import annotations

import copy
import json
import os
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from tqdm import tqdm

from ml.sampler import SKIP_TRAINING_ARTIFACT_SUFFIXES, corpus_file_is_candidate

if TYPE_CHECKING:
    from torch import Tensor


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


def _read_file(p: Path) -> bytes | None:
    try:
        return p.read_bytes()
    except Exception:
        return None


try:
    import wandb

    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False


@dataclass
class RWKVMAMLConfig:
    """Configuration for RWKV MAML training."""

    inner_lr: float = 1e-3
    outer_lr: float = 1e-4
    inner_steps: int = 5
    meta_batch_size: int = 4
    num_epochs: int = 50
    grad_clip: float = 1.0
    first_order: bool = False

    support_size: int = 4096
    query_size: int = 4096
    seq_len: int = 256

    patience: int = 0
    min_delta: float = 1e-4


def compute_bits_per_byte(loss: float) -> float:
    """Convert cross-entropy loss to bits per byte."""
    return loss / np.log(2)


class RWKVMAMLTrainer:
    """MAML trainer for RWKV time-decay parameters.

    Only trains time_decay and time_first parameters - these control the
    time-mixing mechanism in RWKV that determines how quickly the model
    forgets old context.
    """

    def __init__(
        self,
        model: nn.Module,
        config: RWKVMAMLConfig,
        device: torch.device | None = None,
    ) -> None:
        self.model = model
        self.config = config
        self.device = device or torch.device("cpu")

        self.decay_params = []
        for layer in model.layers:
            self.decay_params.extend(
                [
                    layer.time_mix.time_decay,
                    layer.time_mix.time_first,
                ]
            )

        self.loss_fn = nn.CrossEntropyLoss(reduction="mean")
        self.outer_optimizer = Adam(self.decay_params, lr=config.outer_lr)

    def _inner_loop(
        self,
        support_data: Tensor,
        support_targets: Tensor,
        model_copy: nn.Module,
    ) -> nn.Module:
        """Run inner loop adaptation on support set.

        Only updates time_decay and time_first parameters.
        """
        decay_params = []
        for layer in model_copy.layers:
            decay_params.extend(
                [
                    layer.time_mix.time_decay,
                    layer.time_mix.time_first,
                ]
            )
        inner_optimizer = Adam(decay_params, lr=self.config.inner_lr)

        for _ in range(self.config.inner_steps):
            inner_optimizer.zero_grad()

            support_data = support_data.to(self.device)
            support_targets = support_targets.to(self.device)

            logits = model_copy(support_data)[0]
            loss = self.loss_fn(logits.view(-1, 256), support_targets.view(-1))

            loss.backward()

            if self.config.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    decay_params,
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
            logits = adapted_model(query_data)[0]
            loss = self.loss_fn(logits.view(-1, 256), query_targets.view(-1))

        return loss

    def meta_train_step(
        self,
        batch: list[tuple[Tensor, Tensor, Tensor, Tensor]],
    ) -> float:
        """Perform one meta-training step."""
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
                self.decay_params,
                self.config.grad_clip,
            )

        self.outer_optimizer.step()

        return meta_loss

    def fit(
        self,
        episodes: list[tuple[Tensor, Tensor, Tensor, Tensor]],
        num_epochs: int | None = None,
        meta_batch_size: int | None = None,
        validation_episodes: list[tuple[Tensor, Tensor, Tensor, Tensor]] | None = None,
        log_interval: int = 10,
        use_wandb: bool = False,
    ) -> dict[str, list[float]]:
        """Full MAML training loop with per-step early stopping."""
        num_epochs = num_epochs or self.config.num_epochs
        meta_batch_size = meta_batch_size or self.config.meta_batch_size

        history = {"train_loss": [], "val_loss": []}
        global_step = 0

        ema_loss: float | None = None
        ema_decay = 0.99
        best_ema = float("inf")
        steps_without_improvement = 0
        best_decay_state: list[Tensor] | None = None
        early_stopped = False

        for epoch in tqdm(range(num_epochs), desc="MAML Training", unit="epoch"):
            if early_stopped:
                break
            epoch_losses = []

            indices = np.random.permutation(len(episodes))

            for i in range(0, len(episodes), meta_batch_size):
                batch_indices = indices[i : i + meta_batch_size]
                batch = [episodes[j] for j in batch_indices]

                loss = self.meta_train_step(batch)
                epoch_losses.append(loss)
                global_step += 1

                ema_loss = (
                    loss if ema_loss is None else ema_decay * ema_loss + (1 - ema_decay) * loss
                )

                if self.config.patience > 0:
                    if ema_loss < best_ema - self.config.min_delta:
                        best_ema = ema_loss
                        steps_without_improvement = 0
                        best_decay_state = [p.detach().cpu().clone() for p in self.decay_params]
                    else:
                        steps_without_improvement += 1
                        if steps_without_improvement >= self.config.patience:
                            print(
                                f"\nEarly stopping at step {global_step} "
                                f"(no improvement for {self.config.patience} steps, best EMA={best_ema:.4f})"
                            )
                            early_stopped = True
                            break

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
                if ema_loss is not None:
                    log_msg += f", ema={ema_loss:.4f}"
                print(log_msg)

                if use_wandb:
                    wandb.log(
                        {
                            "epoch": epoch + 1,
                            "train_loss": avg_loss,
                            "train_bpb": compute_bits_per_byte(avg_loss),
                            "val_loss": val_loss,
                            "val_bpb": compute_bits_per_byte(val_loss) if val_loss else None,
                            "ema_loss": ema_loss,
                            "global_step": global_step,
                        }
                    )

        if best_decay_state is not None:
            for param, best_val in zip(self.decay_params, best_decay_state):
                param.data.copy_(best_val.to(param.device))
            print(f"\nRestored best decay params (EMA loss={best_ema:.4f})")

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
                logits = adapted_model(query_data)[0]
                loss = self.loss_fn(logits.view(-1, 256), query_targets.view(-1))
                total_loss += loss.item()

        return total_loss / len(episodes)


def create_rwkv_episode(
    data: bytes,
    support_size: int = 4096,
    query_size: int = 4096,
    seq_len: int = 256,
) -> tuple[Tensor, Tensor, Tensor, Tensor] | None:
    """Create a MAML episode from byte data."""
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


def load_rwkv_episodes(
    corpus_dir: Path,
    config: RWKVMAMLConfig,
    max_files: int = 20,
    io_workers: int | None = None,
    parallel_mode: str = "auto",
) -> list[tuple[Tensor, Tensor, Tensor, Tensor]]:
    """Load MAML episodes from corpus directory."""
    print(f"Loading RWKV episodes from {corpus_dir}...")

    files = []
    for file_path in corpus_dir.rglob("*"):
        if corpus_file_is_candidate(file_path, SKIP_TRAINING_ARTIFACT_SUFFIXES):
            files.append(file_path)
            if len(files) >= max_files:
                break

    if not files:
        return []

    if io_workers is None:
        io_workers = _default_parallel_workers(len(files))

    nw = max(1, min(io_workers, len(files)))
    parallel_backend = _effective_parallel_mode(parallel_mode)

    print(f"  Found {len(files)} files, loading with {nw} workers")

    if nw <= 1:
        data_list = []
        for fp in tqdm(files, desc="Loading files"):
            data = _read_file(fp)
            if data:
                data_list.append(data)
    else:
        from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

        chunksize = max(1, len(files) // (nw * 4))
        if parallel_backend == "thread":
            with ThreadPoolExecutor(max_workers=nw) as ex:
                results = list(
                    tqdm(
                        ex.map(_read_file, files, chunksize=chunksize),
                        total=len(files),
                        desc="Loading files",
                    )
                )
        else:
            with ProcessPoolExecutor(max_workers=nw) as ex:
                results = list(
                    tqdm(
                        ex.map(_read_file, files, chunksize=chunksize),
                        total=len(files),
                        desc="Loading files",
                    )
                )
        data_list = [d for d in results if d]

    print(f"  Loaded {len(data_list)} files, creating episodes...")

    episodes = []
    target_episodes = config.meta_batch_size * config.num_epochs

    for data in tqdm(data_list, desc="Creating episodes"):
        episode = create_rwkv_episode(
            data,
            support_size=config.support_size,
            query_size=config.query_size,
            seq_len=config.seq_len,
        )
        if episode is not None:
            episodes.append(episode)
            if len(episodes) >= target_episodes:
                break

    print(f"  Created {len(episodes)} episodes")
    return episodes


def train_rwkv_maml(
    corpus_dir: Path,
    pretrained_path: Path | None,
    output_dir: Path,
    config: RWKVMAMLConfig | None = None,
    model_size: str = "tiny",
    io_workers: int | None = None,
    parallel_mode: str = "auto",
    wandb_project: str | None = None,
    wandb_run_name: str | None = None,
    log_interval: int = 10,
) -> None:
    """Train RWKV with MAML for fast cold-start.

    Args:
        corpus_dir: Directory containing corpus files
        pretrained_path: Path to pre-trained RWKV checkpoint (optional)
        output_dir: Output directory for MAML checkpoint
        config: MAML configuration
        model_size: Model size ("tiny" or "medium")
        io_workers: Parallel workers for I/O
        parallel_mode: auto/thread/process
        wandb_project: W&B project name
        wandb_run_name: W&B run name
        log_interval: Log every N epochs
    """
    config = config or RWKVMAMLConfig()

    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cpu")
    print(f"Device: {device}")

    use_wandb = wandb_project is not None and WANDB_AVAILABLE
    if use_wandb:
        wandb.init(
            project=wandb_project,
            name=wandb_run_name or "rwkv_maml",
            config={
                "model_size": model_size,
                "inner_lr": config.inner_lr,
                "outer_lr": config.outer_lr,
                "inner_steps": config.inner_steps,
                "meta_batch_size": config.meta_batch_size,
                "num_epochs": config.num_epochs,
            },
        )

    from ml.models import RWKVMedium, RWKVTiny

    if model_size == "medium":
        model = RWKVMedium(
            vocab_size=256,
            d_model=192,
            num_layers=3,
        ).to(device)
    else:
        model = RWKVTiny(
            vocab_size=256,
            d_model=128,
            num_layers=2,
        ).to(device)

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,} ({num_params / 1e6:.3f}M)")

    if pretrained_path and pretrained_path.exists():
        print(f"Loading pre-trained weights from {pretrained_path}")
        checkpoint = torch.load(pretrained_path, map_location=device)
        if "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        else:
            model.load_state_dict(checkpoint)
        print("Pre-trained weights loaded successfully")

    print(f"\n{'=' * 70}")
    print("LOADING META-EPISODES")
    print(f"{'=' * 70}")

    episodes = load_rwkv_episodes(
        corpus_dir,
        config,
        io_workers=io_workers,
        parallel_mode=parallel_mode,
    )

    if len(episodes) == 0:
        raise ValueError("No episodes loaded from corpus")

    split_idx = int(0.9 * len(episodes))
    train_episodes = episodes[:split_idx]
    val_episodes = episodes[split_idx:]

    print(f"  Train episodes: {len(train_episodes)}, Val episodes: {len(val_episodes)}")

    print(f"\n{'=' * 70}")
    print("STARTING MAML TRAINING")
    print(f"{'=' * 70}")

    trainer = RWKVMAMLTrainer(model, config, device)
    history = trainer.fit(
        train_episodes,
        validation_episodes=val_episodes,
        log_interval=log_interval,
        use_wandb=use_wandb,
    )

    maml_path = output_dir / "rwkv_maml_init.bin"
    _save_maml_weights(model, maml_path)
    print(f"MAML weights saved to {maml_path}")

    if use_wandb:
        wandb.finish()


def _save_maml_weights(model: nn.Module, path: Path) -> None:
    """Save RWKV MAML weights (only time_decay and time_first)."""
    weights = {}
    for name, param in model.named_parameters():
        if "time_decay" in name or "time_first" in name:
            safe_name = name.replace(".", "_")
            weights[safe_name] = param.detach().cpu().numpy().astype(np.float32)

    with open(path, "wb") as f:
        header = struct.pack("ii", len(weights), sum(w.size for w in weights.values()))
        f.write(header)

        offsets = []
        offset = 8 + len(weights) * 8
        for name in sorted(weights.keys()):
            offsets.append(offset)
            offset += weights[name].size * 4

        for name in sorted(weights.keys()):
            f.write(struct.pack("q", offsets[name]))
            f.write(struct.pack("q", weights[name].size))

        for name in sorted(weights.keys()):
            weights[name].tofile(f)

    metadata = {
        "model": "RWKV",
        "trained_params": list(weights.keys()),
        "num_weights": len(weights),
    }
    with open(path.with_suffix(".json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Saved MAML weights for {len(weights)} parameters")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="RWKV MAML meta-training")
    parser.add_argument(
        "--corpus-dir",
        type=Path,
        required=True,
        help="Path to corpus directory",
    )
    parser.add_argument(
        "--pretrained",
        type=Path,
        default=None,
        help="Path to pre-trained RWKV checkpoint",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./weights"),
        help="Output directory",
    )
    parser.add_argument(
        "--model-size",
        type=str,
        choices=["tiny", "medium"],
        default="tiny",
        help="Model size: tiny (d_model=128, 2 layers) or medium (d_model=192, 3 layers)",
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
        default=50,
        help="Number of meta-training epochs",
    )
    parser.add_argument(
        "--io-workers",
        type=int,
        default=None,
        help="Parallel workers for I/O",
    )
    parser.add_argument(
        "--parallel-mode",
        default="auto",
        help="auto, thread, or process",
    )
    parser.add_argument(
        "--wandb-project",
        type=str,
        default=None,
        help="W&B project name",
    )
    parser.add_argument(
        "--wandb-run-name",
        type=str,
        default=None,
        help="W&B run name",
    )
    parser.add_argument(
        "--log-interval",
        type=int,
        default=10,
        help="Log every N epochs",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=0,
        help="Early stopping patience in meta-steps (0 = disabled)",
    )
    parser.add_argument(
        "--min-delta",
        type=float,
        default=1e-4,
        help="Minimum EMA improvement for early stopping",
    )

    args = parser.parse_args()

    config = RWKVMAMLConfig(
        inner_lr=args.inner_lr,
        outer_lr=args.outer_lr,
        inner_steps=args.inner_steps,
        meta_batch_size=args.meta_batch_size,
        num_epochs=args.num_epochs,
        patience=args.patience,
        min_delta=args.min_delta,
    )

    train_rwkv_maml(
        corpus_dir=args.corpus_dir,
        pretrained_path=args.pretrained,
        output_dir=args.output_dir,
        config=config,
        model_size=args.model_size,
        io_workers=args.io_workers,
        parallel_mode=args.parallel_mode,
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run_name,
        log_interval=args.log_interval,
    )
