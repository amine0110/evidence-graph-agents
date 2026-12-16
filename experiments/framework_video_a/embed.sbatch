#!/bin/bash
# Video A: Qwen3-Embedding-8B vectors for the caption segments and the class descriptions.
# Submit from ~/va:  sbatch code/embed.sbatch     (never pass --mem on this cluster)
#SBATCH --job-name=va_embed
#SBATCH --partition=rtx40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --output=/home/MokhtariM/va/logs/%x_%j.out
#SBATCH --error=/home/MokhtariM/va/logs/%x_%j.err
set -euo pipefail
cd "$HOME/va"
export PYTHONPATH=$HOME/va/lib:$HOME/c3/vlib TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python3 code/embed.py --captions code/classes.jsonl --out data/classes_qwen3.npz --batch 64
python3 code/embed.py --captions data/captions.jsonl --out data/emb_qwen3.npz --batch 64
