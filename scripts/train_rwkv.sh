#!/bin/bash
#SBATCH --partition=gpuPartition
#SBATCH --nodelist=atari
#SBATCH --cpus-per-task=30
#SBATCH --threads-per-core=2
#SBATCH --job-name=RWKV-compressor
#SBATCH --output=RWKV-compressor_%j.out
#SBATCH --error=RWKV-compressor_%j.err
#SBATCH --gres=gpu:1

set -euo pipefail


export PYTHONUNBUFFERED=1

export WANDB_ENTITY="andreribeiro87-universidade-de-aveiro"
export WANDB_API_KEY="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"

export PYTHON_GIL=0

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# ── defaults ────────────────────────────────────────────────────────────────
CORPUS_DIR="${PROJECT_ROOT}/train-data"
OUTPUT_DIR="${PROJECT_ROOT}/weights"
D_MODEL=128
NUM_LAYERS=2
BATCH_SIZE=512
SEQ_LEN=256
LEARNING_RATE=1e-3
NUM_EPOCHS=5
WANDB_PROJECT="${WANDB_PROJECT:-nexus-compress}"
WANDB_RUN_NAME="d_model=$D_MODEL-num_layers=$NUM_LAYERS-batch_size=$BATCH_SIZE-seq_len=$SEQ_LEN-learning_rate=$LEARNING_RATE-num_epochs=$NUM_EPOCHS"
DEVICE="auto"

# ── validation ──────────────────────────────────────────────────────────────
if [[ ! -d "$CORPUS_DIR" ]]; then
	echo "Error: corpus directory not found: $CORPUS_DIR" >&2
	exit 1
fi

cd "$PROJECT_ROOT/ml"

echo "=========================================="
echo "RWKV PRE-TRAINING"
echo "=========================================="
echo "Corpus:       $CORPUS_DIR"
echo "Output:       $OUTPUT_DIR"
echo "d_model:      $D_MODEL"
echo "Layers:       $NUM_LAYERS"
echo "Batch size:   $BATCH_SIZE"
echo "Seq length:   $SEQ_LEN"
echo "Learning rate: $LEARNING_RATE"
echo "Epochs:       $NUM_EPOCHS"
echo "Device:       $DEVICE"
if [[ -n "$WANDB_PROJECT" ]]; then
	echo "W&B project:  $WANDB_PROJECT"
	echo "W&B run:      $WANDB_RUN_NAME"
fi
echo "=========================================="

# ── run training ────────────────────────────────────────────────────────────
PYTHON_GIL=0 uv run main.py train-rwkv-pretrain \
	-c "$CORPUS_DIR" \
	-o "$OUTPUT_DIR" \
	--d-model "$D_MODEL" \
	--num-layers "$NUM_LAYERS" \
	--batch-size "$BATCH_SIZE" \
	--seq-len "$SEQ_LEN" \
	--lr "$LEARNING_RATE" \
	--epochs "$NUM_EPOCHS" \
	--device "$DEVICE" \
	${WANDB_PROJECT:+--wandb-project "$WANDB_PROJECT"} \
	${WANDB_RUN_NAME:+--wandb-run-name "$WANDB_RUN_NAME"}
