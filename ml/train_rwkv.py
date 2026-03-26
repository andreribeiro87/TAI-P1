#!/usr/bin/env python3
"""Pre-training script for RWKV on next-byte prediction.

This script performs the initial pre-training of RWKV on byte prediction
using the Silesia corpus. The trained weights serve as initialization for
subsequent MAML meta-training.

RWKV is O(1) per token during inference (no growing KV-cache), making
it ideal for online sequential compression. It captures smooth temporal
trends in data, complementing Mamba3's sparse long-range pattern matching.

Training objective: Next-byte prediction (cross-entropy loss)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

from ml.models import RWKVTiny
from ml.train_mamba3 import ByteSequenceDataset, cosine_decay_with_warmup

try:
    import wandb

    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False


@dataclass
class RWKVPretrainConfig:
    """Configuration for RWKV pre-training."""

    vocab_size: int = 256
    d_model: int = 128
    num_layers: int = 2
    hidden_factor: int = 4

    batch_size: int = 64
    seq_len: int = 256
    learning_rate: float = 1e-3
    weight_decay: float = 0.01
    num_epochs: int = 10
    grad_clip: float = 1.0
    warmup_steps: int = 300

    device: str = "auto"
    log_interval: int = 100
    save_interval: int = 5


def train_rwkv_pretrain(
    corpus_dir: Path,
    output_dir: Path,
    config: RWKVPretrainConfig | None = None,
    wandb_project: str | None = None,
    wandb_run_name: str | None = None,
) -> dict[str, list[float]]:
    """Train RWKV on next-byte prediction.

    Args:
        corpus_dir: Directory containing corpus files
        output_dir: Output directory for checkpoints
        config: Training configuration
        wandb_project: W&B project name
        wandb_run_name: W&B run name

    Returns:
        Training history dictionary
    """
    config = config or RWKVPretrainConfig()
    output_dir = output_dir / "rwkv"
    output_dir.mkdir(parents=True, exist_ok=True)

    if config.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(config.device)

    print(f"\n{'=' * 70}")
    print("RWKV PRE-TRAINING")
    print(f"{'=' * 70}")
    print(f"Device: {device}")
    print(f"Config: {config}")

    use_wandb = wandb_project is not None and WANDB_AVAILABLE
    if use_wandb:
        wandb.init(
            project=wandb_project,
            name=wandb_run_name if wandb_run_name is not None else "rwkv_pretrain",
            config={
                "vocab_size": config.vocab_size,
                "d_model": config.d_model,
                "num_layers": config.num_layers,
                "hidden_factor": config.hidden_factor,
                "batch_size": config.batch_size,
                "seq_len": config.seq_len,
                "learning_rate": config.learning_rate,
                "weight_decay": config.weight_decay,
                "num_epochs": config.num_epochs,
                "grad_clip": config.grad_clip,
                "warmup_steps": config.warmup_steps,
            },
        )

    model = RWKVTiny(
        vocab_size=config.vocab_size,
        d_model=config.d_model,
        num_layers=config.num_layers,
        hidden_factor=config.hidden_factor,
    ).to(device)

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,} ({num_params / 1e6:.2f}M)")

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

    history: dict[str, list[float]] = {"train_loss": [], "lr": [], "bits_per_byte": []}
    global_step = 0

    print(f"\n{'=' * 70}")
    print("STARTING TRAINING")
    print(f"{'=' * 70}")
    print(f"Total epochs: {config.num_epochs}")
    print(f"Steps per epoch: {len(dataloader)}")
    print(f"Total steps: {total_steps}")

    for epoch in range(config.num_epochs):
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

            loss = loss_fn(logits.view(-1, config.vocab_size), batch_y.view(-1))

            loss.backward()

            if config.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    config.grad_clip,
                )

            optimizer.step()

            epoch_loss += loss.item()
            num_batches += 1
            global_step += 1

            if global_step % config.log_interval == 0:
                avg_loss = epoch_loss / num_batches
                bits_per_byte = avg_loss / np.log(2)
                pbar.set_postfix(
                    {
                        "loss": f"{avg_loss:.4f}",
                        "bpb": f"{bits_per_byte:.2f}",
                        "lr": f"{lr:.2e}",
                    }
                )

                if use_wandb:
                    wandb.log(
                        {
                            "train_loss": avg_loss,
                            "bits_per_byte": bits_per_byte,
                            "learning_rate": lr,
                            "global_step": global_step,
                            "epoch": epoch + 1,
                        }
                    )

        avg_epoch_loss = epoch_loss / num_batches
        bpb = avg_epoch_loss / np.log(2)
        history["train_loss"].append(avg_epoch_loss)
        history["lr"].append(lr)
        history["bits_per_byte"].append(bpb)

        print(f"Epoch {epoch + 1}/{config.num_epochs}: loss={avg_epoch_loss:.4f} ({bpb:.2f} bpb)")

        if (epoch + 1) % config.save_interval == 0:
            checkpoint_path = output_dir / f"rwkv_pretrain_epoch{epoch + 1}.pt"
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "config": {
                        "vocab_size": config.vocab_size,
                        "d_model": config.d_model,
                        "num_layers": config.num_layers,
                        "hidden_factor": config.hidden_factor,
                    },
                },
                checkpoint_path,
            )
            print(f"  Saved checkpoint to {checkpoint_path}")

    final_path = output_dir / "rwkv_pretrain_final.pt"
    torch.save(
        {
            "epoch": config.num_epochs,
            "model_state_dict": model.state_dict(),
            "config": {
                "vocab_size": config.vocab_size,
                "d_model": config.d_model,
                "num_layers": config.num_layers,
                "hidden_factor": config.hidden_factor,
            },
        },
        final_path,
    )
    print(f"Final model saved to {final_path}")

    metadata = {
        "model": "RWKVTiny",
        "num_parameters": num_params,
        "final_loss": history["train_loss"][-1],
        "final_bpb": history["bits_per_byte"][-1],
        "num_epochs": config.num_epochs,
        "d_model": config.d_model,
        "num_layers": config.num_layers,
    }
    metadata_path = output_dir / "rwkv_pretrain_metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Metadata saved to {metadata_path}")

    if use_wandb:
        wandb.finish()

    return history


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="RWKV pre-training for next-byte prediction")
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
        "--d-model",
        type=int,
        default=128,
        help="Model dimension",
    )
    parser.add_argument(
        "--num-layers",
        type=int,
        default=2,
        help="Number of RWKV layers",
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
        default=1e-3,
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

    args = parser.parse_args()

    config = RWKVPretrainConfig(
        d_model=args.d_model,
        num_layers=args.num_layers,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        learning_rate=args.learning_rate,
        num_epochs=args.num_epochs,
        log_interval=args.log_interval,
    )

    train_rwkv_pretrain(
        corpus_dir=args.corpus_dir,
        output_dir=args.output_dir,
        config=config,
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run_name,
    )
