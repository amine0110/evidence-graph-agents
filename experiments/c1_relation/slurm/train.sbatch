#!/bin/bash
# C1 relation model: one line of TASKS per array element, "<out dir> <arguments to train.py>".
# Submit from ~/c1:  sbatch --array=1-$(wc -l < tasks.txt)%4 --export=ALL,TASKS=tasks.txt code/experiments/c1_relation/slurm/train.sbatch
#SBATCH --job-name=c1_train
#SBATCH --partition=rtx30
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=0-06:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
# torch 2.11+cu128 (driver 570 on the 3090 nodes cannot run the cu130 build). Partition can be overridden with -p.
# Never pass --mem on this cluster: no memory is configured and the job is rejected.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
line=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$TASKS")
out=${line%% *}; args=${line#* }
if [ -f "$out/run.json" ]; then echo "done already: $out"; exit 0; fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
export PYTHONPATH=$HOME/c1/lib:${C1_TORCH_LIB:-$HOME/c3/vlib}
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1
# shellcheck disable=SC2086
python3 code/experiments/c1_relation/train.py --pairs data/eval_pairs.csv \
    --folds code/experiments/c1_relation/frozen/folds.csv --out "$out" $args
