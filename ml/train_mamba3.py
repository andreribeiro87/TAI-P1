#!/usr/bin/env python3
"""Pre-training script for Mamba3 on next-byte prediction.

This script performs the initial pre-training of Mamba3 on byte prediction
using the Silesia corpus. The trained weights serve as initialization for
subsequent MAML meta-training.

Training objective: Next-byte prediction (cross-entropy loss)
"""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, IterableDataset
from tqdm import tqdm

from ml.sampler import (
    SKIP_TRAINING_ARTIFACT_SUFFIXES,
    corpus_file_is_candidate,
)

try:
    import wandb

    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False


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


@dataclass
class Mamba3PretrainConfig:
    """Configuration for Mamba3 pre-training."""

    vocab_size: int = 256
    d_model: int = 128
    d_state: int = 16
    n_layer_pairs: int = 2
    d_conv: int = 4
    head_dim: int = 64
    expand_factor: float = 2.0

    use_mimo: bool = True
    use_complex: bool = True
    use_trapezoidal: bool = True

    batch_size: int = 64
    seq_len: int = 256
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    num_epochs: int = 10
    grad_clip: float = 1.0
    warmup_steps: int = 500

    device: str = "auto"
    log_interval: int = 100
    save_interval: int = 1000

    patience: int = 0
    min_delta: float = 1e-4


class ByteSequenceDataset(IterableDataset):
    """Iterable dataset for byte sequences from corpus."""

    def __init__(
        self,
        corpus_dir: Path,
        seq_len: int = 256,
        shuffle: bool = True,
        parallel_mode: str = "auto",
        io_workers: int | None = None,
    ):
        self.corpus_dir = corpus_dir
        self.seq_len = seq_len
        self.shuffle = shuffle
        self.parallel_mode = parallel_mode
        self.io_workers = io_workers or _default_parallel_workers(20)

    def _corpus_paths(self) -> list[Path]:
        files: list[Path] = []
        for file_path in self.corpus_dir.rglob("*"):
            if corpus_file_is_candidate(file_path, SKIP_TRAINING_ARTIFACT_SUFFIXES):
                files.append(file_path)
        return files

    def __len__(self) -> int:
        files = self._corpus_paths()
        if not files:
            return 0
        total_bytes = 0
        for p in files:
            try:
                total_bytes += p.stat().st_size
            except OSError:
                continue
        step = self.seq_len + 1
        return max(0, (total_bytes - 1) // step)

    def _load_corpus_files(self) -> list[bytes]:
        files = self._corpus_paths()

        if not files:
            raise ValueError(f"No corpus files found in {self.corpus_dir}")

        parallel_backend = _effective_parallel_mode(self.parallel_mode)
        nw = max(1, min(self.io_workers, len(files)))

        if nw <= 1:
            data_list: list[bytes] = []
            for fp in tqdm(files, desc="Loading corpus files"):
                data = _read_file(fp)
                if data:
                    data_list.append(data)
            results = data_list
        else:
            chunksize = max(1, len(files) // (nw * 4))
            if parallel_backend == "thread":
                with ThreadPoolExecutor(max_workers=nw) as ex:
                    results = list(
                        tqdm(
                            ex.map(_read_file, files, chunksize=chunksize),
                            total=len(files),
                            desc="Loading corpus files",
                        )
                    )
            else:
                with ProcessPoolExecutor(max_workers=nw) as ex:
                    results = list(
                        tqdm(
                            ex.map(_read_file, files, chunksize=chunksize),
                            total=len(files),
                            desc="Loading corpus files",
                        )
                    )

        return [d for d in results if d]

    def __iter__(self):
        data_list = self._load_corpus_files()
        all_data = b"".join(data_list)

        if self.shuffle:
            all_data = bytearray(all_data)
            np.random.shuffle(all_data)
            all_data = bytes(all_data)

        data_len = len(all_data)
        step = self.seq_len + 1

        for i in range(0, data_len - step, step):
            seq = all_data[i : i + step]
            if len(seq) == step:
                x = torch.tensor(list(seq[:-1]), dtype=torch.long)
                y = torch.tensor(list(seq[1:]), dtype=torch.long)
                yield x, y


def cosine_decay_with_warmup(
    step: int,
    total_steps: int,
    warmup_steps: int,
    base_lr: float,
) -> float:
    """Cosine learning rate decay with linear warmup."""
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    else:
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        return base_lr * 0.5 * (1 + np.cos(np.pi * progress))


def train_mamba3_pretrain(
    corpus_dir: Path,
    output_dir: Path,
    config: Mamba3PretrainConfig | None = None,
    wandb_project: str | None = None,
    wandb_run_name: str | None = None,
) -> dict[str, list[float]]:
    """Train Mamba3 on next-byte prediction.

    Args:
        corpus_dir: Directory containing corpus files
        output_dir: Output directory for checkpoints
        config: Training configuration
        wandb_project: W&B project name
        wandb_run_name: W&B run name

    Returns:
        Training history dictionary
    """
    config = config or Mamba3PretrainConfig()
    output_dir = output_dir / "mamba3"
    output_dir.mkdir(parents=True, exist_ok=True)

    if config.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(config.device)

    print(f"\n{'=' * 70}")
    print("MAMBA3 PRE-TRAINING")
    print(f"{'=' * 70}")
    print(f"Device: {device}")
    print(f"Config: {config}")

    use_wandb = wandb_project is not None and WANDB_AVAILABLE
    if use_wandb:
        wandb.init(
            project=wandb_project,
            name=wandb_run_name if wandb_run_name is not None else "mamba3_pretrain",
            config={
                "vocab_size": config.vocab_size,
                "d_model": config.d_model,
                "d_state": config.d_state,
                "n_layer_pairs": config.n_layer_pairs,
                "batch_size": config.batch_size,
                "seq_len": config.seq_len,
                "learning_rate": config.learning_rate,
                "num_epochs": config.num_epochs,
            },
        )

    from ml.models_mamba3 import Mamba3V3

    model = Mamba3V3(
        vocab_size=config.vocab_size,
        d_model=config.d_model,
        d_state=config.d_state,
        n_layers=config.n_layer_pairs,
        d_conv=config.d_conv,
        head_dim=config.head_dim,
        expand_factor=config.expand_factor,
        use_mimo=config.use_mimo,
        use_complex=config.use_complex,
        use_trapezoidal=config.use_trapezoidal,
    ).to(device)

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")

    print(f"\n{'=' * 70}")
    print("LOADING DATASET")
    print(f"{'=' * 70}")

    dataset = ByteSequenceDataset(
        corpus_dir=corpus_dir,
        seq_len=config.seq_len,
        shuffle=True,
    )

    num_samples = len(dataset)
    print(f"Samples per epoch: {num_samples:,}")

    dataloader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        num_workers=0,
    )

    total_steps = len(dataloader) * config.num_epochs

    optimizer = AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    loss_fn = nn.CrossEntropyLoss(reduction="mean")

    history = {"train_loss": [], "lr": []}
    global_step = 0
    epoch_losses = []

    ema_loss: float | None = None
    ema_decay = 0.99
    best_ema = float("inf")
    steps_without_improvement = 0
    best_state_dict = None
    early_stopped = False

    print(f"\n{'=' * 70}")
    print("STARTING TRAINING")
    print(f"{'=' * 70}")
    print(f"Total epochs: {config.num_epochs}")
    print(f"Steps per epoch: {len(dataloader)}")
    print(f"Total steps: {total_steps}")
    if config.patience > 0:
        print(f"Early stopping: patience={config.patience} steps, min_delta={config.min_delta}")

    for epoch in range(config.num_epochs):
        if early_stopped:
            break
        model.train()
        epoch_loss = 0.0
        num_batches = 0

        pbar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{config.num_epochs}")

        for batch_x, batch_y in pbar:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            lr = cosine_decay_with_warmup(
                global_step,
                total_steps,
                config.warmup_steps,
                config.learning_rate,
            )
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr

            optimizer.zero_grad()

            logits, _ = model(batch_x)

            loss = loss_fn(logits.view(-1, 256), batch_y.view(-1))

            loss.backward()

            if config.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    config.grad_clip,
                )

            optimizer.step()

            step_loss = loss.item()
            epoch_loss += step_loss
            num_batches += 1
            global_step += 1

            ema_loss = (
                step_loss
                if ema_loss is None
                else ema_decay * ema_loss + (1 - ema_decay) * step_loss
            )

            if config.patience > 0 and global_step > config.warmup_steps:
                if ema_loss < best_ema - config.min_delta:
                    best_ema = ema_loss
                    steps_without_improvement = 0
                    best_state_dict = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                else:
                    steps_without_improvement += 1
                    if steps_without_improvement >= config.patience:
                        print(
                            f"\nEarly stopping at step {global_step} "
                            f"(no improvement for {config.patience} steps, best EMA={best_ema:.4f})"
                        )
                        early_stopped = True
                        break

            if global_step % config.log_interval == 0:
                avg_loss = epoch_loss / num_batches
                bits_per_byte = avg_loss / np.log(2)
                postfix = {
                    "loss": f"{avg_loss:.4f}",
                    "bpb": f"{bits_per_byte:.2f}",
                    "lr": f"{lr:.2e}",
                }
                if ema_loss is not None:
                    postfix["ema"] = f"{ema_loss:.4f}"
                if config.patience > 0 and global_step > config.warmup_steps:
                    postfix["wait"] = f"{steps_without_improvement}/{config.patience}"
                pbar.set_postfix(postfix)

                if use_wandb:
                    wandb.log(
                        {
                            "train_loss": avg_loss,
                            "bits_per_byte": bits_per_byte,
                            "learning_rate": lr,
                            "ema_loss": ema_loss,
                            "global_step": global_step,
                            "epoch": epoch + 1,
                        }
                    )

        avg_epoch_loss = epoch_loss / num_batches
        history["train_loss"].append(avg_epoch_loss)
        history["lr"].append(config.learning_rate)

        print(
            f"Epoch {epoch + 1}/{config.num_epochs}: loss={avg_epoch_loss:.4f} ({avg_epoch_loss / np.log(2):.2f} bpb)"
        )

        if (epoch + 1) % 5 == 0:
            checkpoint_path = output_dir / f"mamba3_pretrain_epoch{epoch + 1}.pt"
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "config": {
                        "vocab_size": config.vocab_size,
                        "d_model": config.d_model,
                        "d_state": config.d_state,
                        "n_layer_pairs": config.n_layer_pairs,
                    },
                },
                checkpoint_path,
            )
            print(f"  Saved checkpoint to {checkpoint_path}")

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)
        print(f"\nRestored best model (EMA loss={best_ema:.4f})")

    final_path = output_dir / "mamba3_pretrain_final.pt"
    torch.save(
        {
            "epoch": config.num_epochs,
            "model_state_dict": model.state_dict(),
            "config": {
                "vocab_size": config.vocab_size,
                "d_model": config.d_model,
                "d_state": config.d_state,
                "n_layer_pairs": config.n_layer_pairs,
            },
        },
        final_path,
    )
    print(f"Final model saved to {final_path}")

    metadata = {
        "num_parameters": num_params,
        "final_loss": history["train_loss"][-1],
        "num_epochs": config.num_epochs,
    }
    metadata_path = output_dir / "mamba3_pretrain_metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    if use_wandb:
        wandb.finish()

    return history


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Mamba3 pre-training for next-byte prediction")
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
        help="Output directory for checkpoints",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Batch size",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=256,
        help="Sequence length",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-4,
        help="Learning rate",
    )
    parser.add_argument(
        "--num-epochs",
        type=int,
        default=10,
        help="Number of epochs",
    )
    parser.add_argument(
        "--log-interval",
        type=int,
        default=100,
        help="Log every N steps",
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
    parser.add_argument(
        "--patience",
        type=int,
        default=0,
        help="Early stopping patience (0 = disabled)",
    )
    parser.add_argument(
        "--min-delta",
        type=float,
        default=1e-4,
        help="Minimum improvement for early stopping",
    )

    args = parser.parse_args()

    config = Mamba3PretrainConfig(
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        learning_rate=args.learning_rate,
        num_epochs=args.num_epochs,
        log_interval=args.log_interval,
        patience=args.patience,
        min_delta=args.min_delta,
    )

    train_mamba3_pretrain(
        corpus_dir=args.corpus_dir,
        output_dir=args.output_dir,
        config=config,
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run_name,
    )
