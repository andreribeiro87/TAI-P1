#!/bin/bash
# Lightweight RWKV training - local (no SLURM)
# Usage: ./scripts/train_rwkv_local.sh [--no-wandb] [--epochs 5] [--batch-size 32]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# Parse args, pass everything through
EXTRA_ARGS=()
WANDB_PROJECT="${WANDB_PROJECT:-nexus-compress}"
WANDB_RUN_NAME="${WANDB_RUN_NAME:-rwkv-pretrain-local}"

while [[ $# -gt 0 ]]; do
	case "$1" in
	--no-wandb)
		WANDB_PROJECT=""
		shift
		;;
	--wandb-project)
		WANDB_PROJECT="$2"
		shift 2
		;;
	--wandb-run-name)
		WANDB_RUN_NAME="$2"
		shift 2
		;;
	*)
		EXTRA_ARGS+=("$1")
		shift
		;;
	esac
done

cd "$PROJECT_ROOT/ml"

echo "Training RWKV (local mode)..."
echo "Corpus: $PROJECT_ROOT/train-data"

PYTHON_GIL=0 uv run main.py train-rwkv-pretrain \
	-c "$PROJECT_ROOT/train-data" \
	-o "$PROJECT_ROOT/weights" \
	${WANDB_PROJECT:+--wandb-project "$WANDB_PROJECT"} \
	${WANDB_RUN_NAME:+--wandb-run-name "$WANDB_RUN_NAME"} \
	"${EXTRA_ARGS[@]}"

echo ""
echo "Done. Weights saved to $PROJECT_ROOT/weights/rwkv/"
