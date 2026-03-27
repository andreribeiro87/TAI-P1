#!/bin/bash
#SBATCH --partition=gpuPartition
#SBATCH --nodelist=atari
#SBATCH --cpus-per-task=30
#SBATCH --threads-per-core=2
#SBATCH --job-name=MLP-compressor
#SBATCH --output=MLP-compressor_%j.out
#SBATCH --error=MLP-compressor_%j.err
#SBATCH --gres=gpu:1

cd ml

PYTHON_GIL=0 uv run main.py train-reorder -c ../train-data --document-scope top_level