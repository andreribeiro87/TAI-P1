#!/bin/bash
#SBATCH --partition=gpuPartition
#SBATCH --nodelist=atari
#SBATCH --cpus-per-task=30
#SBATCH --threads-per-core=2
#SBATCH --job-name=xgb-compressor
#SBATCH --output=xgb-compressor_%j.out
#SBATCH --error=xgb-compressor_%j.err
#SBATCH --gres=gpu:2

export PYTHONUNBUFFERED=1

export WANDB_ENTITY="andreribeiro87-universidade-de-aveiro"
export WANDB_API_KEY="naoequeagorafacadiferencanaoeverdade"

export PYTHON_GIL=0


# uv run main.py train-reorder -c ../train-data  --io-workers 60  2>&1

# uv run main.py train-reorder -c ../train-data-images  --io-workers 60 --domain image   2>&1

# uv run main.py train-xgb -c ../train-data  --device cuda --io-workers 60 2>&1

# uv run main.py train-xgb -c ../train-data-images  --device cuda --io-workers 60 2>&1


# uv run main.py train-reorder -c ../train-data-images --domain image --io-workers 60 2>&1


# uv run main.py train-knn --corpus-dir ../train-data 2>&1
# uv run main.py train-mondrian --corpus-dir ../train-data 2>&1

uv run nexus-ml label-chunks \
  --corpus-dir train-data \
  --output-dir eda_output/chunk_labels_text_full_ratio \
  --domain text \
  --block-size 65536 \
  --objective ratio \
  --parallel-mode auto 2>&1

uv run nexus-ml label-chunks \
  --corpus-dir train-data-images \
  --output-dir eda_output/chunk_labels_image_full_ratio \
  --domain image \
  --block-size 65536 \
  --objective ratio \
  --parallel-mode auto 2>&1

# uv run nexus-ml train-reorder \
#   --chunk-labels-dir eda_output/chunk_labels_text_full_ratio \
#   --domain text \
#   --output-dir ml/weights \
#   --epochs 100 \
#   --batch-size 512 \
#   --hidden-dim 96 \
#   --lr 0.001 \
#   --warmup-epochs 5 \
#   --dropout 0.1 \
#   --soft-labels \
#   --soft-label-temp 3.0 \
#   --mixup-alpha 0.3 \
#   --device auto 2>&1

uv run nexus-ml train-reorder-xgb \
  --chunk-labels-dir eda_output/chunk_labels_text_full_ratio \
  --domain text \
  --output-dir ml/weights \
  --n-estimators 500 \
  --max-depth 8 \
  --lr 0.05 \
  --subsample 0.8 \
  --colsample-bytree 0.8 \
  --min-child-weight 5 \
  --reg-alpha 0.1 \
  --reg-lambda 1.0 \
  --gamma 0.1 \
  --weight-cap 3.0 \
  --validation-ratio 0.1 \
  --early-stopping-rounds 50 \
  --device auto 2>&1

uv run nexus-ml train-reorder-xgb \
  --chunk-labels-dir eda_output/chunk_labels_image_full_ratio \
  --domain image \
  --output-dir ml/weights \
  --n-estimators 500 \
  --max-depth 8 \
  --lr 0.05 \
  --subsample 0.8 \
  --colsample-bytree 0.8 \
  --min-child-weight 5 \
  --reg-alpha 0.1 \
  --reg-lambda 1.0 \
  --gamma 0.1 \
  --weight-cap 3.0 \
  --validation-ratio 0.1 \
  --early-stopping-rounds 50 \
  --device auto 2>&1

uv run nexus-ml train-xgb \
  --chunk-labels-dir eda_output/chunk_labels_text_full_ratio \
  --output-dir ml/weights \
  --mode empirical-models \
  --objective ratio \
  --transform-mode learned-reorder \
  --block-size 65536 \
  --n-estimators 300 \
  --max-depth 6 \
  --lr 0.05 \
  --validation-ratio 0.2 \
  --top-k 3 \
  --device auto 2>&1
