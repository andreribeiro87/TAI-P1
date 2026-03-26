#!/bin/bash
#SBATCH --partition=gpuPartition
#SBATCH --nodelist=atari
#SBATCH --cpus-per-task=30
#SBATCH --threads-per-core=2
#SBATCH --job-name=MLP-compressor
#SBATCH --output=MLP-compressor_%j.out
#SBATCH --error=MLP-compressor_%j.err
#SBATCH --gres=gpu:1

set -e

cd ../ml


export PYTHONUNBUFFERED=1

export WANDB_ENTITY="andreribeiro87-universidade-de-aveiro"
export WANDB_API_KEY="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"

export PYTHON_GIL=0

CORPUS_DIR="${1:-../train-data}"
WEIGHTS_DIR="./weights/search"
RESULTS_FILE="./weights/search_results.txt"

echo "=============================================="
echo "  MAMBA3 ARCHITECTURE SEARCH & MAML"
echo "=============================================="
echo "Corpus: $CORPUS_DIR"
echo "=============================================="

mkdir -p "$WEIGHTS_DIR"
echo "config_name,model_params" >"$RESULTS_FILE"

train_config() {
	local name=$1
	local d_model=$2
	local d_state=$3
	local n_layers=$4
	local mimo=$5
	local complex=$6
	local trapezoidal=$7

	echo ""
	echo "============================================"
	echo "  TESTING: $name"
	echo "============================================"
	echo "  d_model: $d_model | d_state: $d_state | n_layers: $n_layers"
	echo "  mimo: $mimo | complex: $complex | trapezoidal: $trapezoidal"

	local output_dir="$WEIGHTS_DIR/$name"
	mkdir -p "$output_dir"

	local mimo_flag=""
	local complex_flag=""
	local trapezoidal_flag=""

	[ "$mimo" = "true" ] && mimo_flag="--mimo" || mimo_flag="--no-mimo"
	[ "$complex" = "true" ] && complex_flag="--complex" || complex_flag="--no-complex"
	[ "$trapezoidal" = "true" ] && trapezoidal_flag="--trapezoidal" || trapezoidal_flag="--no-trapezoidal"

	uv run python -m ml.main train-mamba3-pretrain \
		-c "$CORPUS_DIR" \
		-o "$output_dir" \
		--d-model "$d_model" \
		--d-state "$d_state" \
		--n-layers "$n_layers" \
		$mimo_flag $complex_flag $trapezoidal_flag \
		--epochs 3 \
		--batch-size 32 \
		--seq-len 256 \
		--lr 0.0001 \
		--log-interval 50 \
		--device auto

	echo "  Done: $output_dir"

	local params=$(uv run python -c "
import torch
from ml.models_mamba3 import Mamba3V3
model = Mamba3V3(d_model=$d_model, d_state=$d_state, n_layers=$n_layers, 
                 use_mimo=$mimo, use_complex=$complex, use_trapezoidal=$trapezoidal)
print(sum(p.numel() for p in model.parameters()))
" 2>/dev/null)

	echo "  Params: $params"
	echo "$name,$params" >>"$RESULTS_FILE"
}

echo ""
echo "=============================================="
echo "  PHASE 1: TINY CONFIGURATIONS"
echo "=============================================="

train_config "tiny_baseline" 128 16 2 true true true
train_config "tiny_no_mimo" 128 16 2 false true true
train_config "tiny_no_complex" 128 16 2 true false true
train_config "tiny_no_trapezoidal" 128 16 2 true true false

echo ""
echo "=============================================="
echo "  PHASE 1: SMALL CONFIGURATIONS"
echo "=============================================="

train_config "small_baseline" 256 32 2 true true true
train_config "small_no_mimo" 256 32 2 false true true
train_config "small_no_complex" 256 32 2 true false true
train_config "small_no_trapezoidal" 256 32 2 true true false

echo ""
echo "=============================================="
echo "  PHASE 1: MEDIUM CONFIGURATIONS"
echo "=============================================="

train_config "medium_baseline" 256 64 4 true true true
train_config "medium_no_mimo" 256 64 4 false true true
train_config "medium_no_complex" 256 64 4 true false true
train_config "medium_no_trapezoidal" 256 64 4 true true false

echo ""
echo "=============================================="
echo "  PHASE 2: RESULTS SUMMARY"
echo "=============================================="
cat "$RESULTS_FILE"

echo ""
echo "=============================================="
echo "  PHASE 3: MAML ON BEST CONFIGURATION"
echo "=============================================="

BEST_CONFIG="medium_baseline"
BEST_DIR="$WEIGHTS_DIR/$BEST_CONFIG"

echo "Using: $BEST_CONFIG"
echo "Checkpoint: $BEST_DIR/mamba3_pretrain_final.pt"

uv run python -m ml.main train-mamba3-maml \
	-c "$CORPUS_DIR" \
	--pretrained "$BEST_DIR/mamba3_pretrain_final.pt" \
	-o "$BEST_DIR" \
	--epochs 20 \
	--inner-steps 5 \
	--meta-batch-size 4 \
	--log-interval 5 \
	--device auto

echo ""
echo "=============================================="
echo "  COMPLETE!"
echo "=============================================="
echo ""
echo "Best config: $BEST_CONFIG"
echo "Pre-trained: $BEST_DIR/mamba3_pretrain_final.pt"
echo "MAML weights: $BEST_DIR/mamba3_maml_init.bin"
echo "=============================================="
