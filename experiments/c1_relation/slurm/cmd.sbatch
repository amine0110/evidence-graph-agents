#!/bin/bash
# One-off C1 GPU job: runs the command in $CMD from ~/c1 with the C1 Python libraries.
# Submit from ~/c1:  sbatch --export=ALL,CMD="python3 code/... args" [-p rtx30] code/experiments/c1_relation/slurm/cmd.sbatch
#SBATCH --job-name=c1_cmd
#SBATCH --partition=rtx30
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=0-04:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Never pass --mem on this cluster.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
export PYTHONPATH=$HOME/c1/lib:${C1_TORCH_LIB:-$HOME/c3/vlib}
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1
eval "$CMD"
