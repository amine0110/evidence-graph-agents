#!/bin/bash
# C2: one model, one GPU: llama-server, then vendor/run.py (answers) and vendor/score.py (exact label
# probabilities, protocol amendment A2) on packs/c2.jsonl. Same server flags as the LLM context protocol.
# Submit from ~/c2/code/experiments/c2_reasoning:
#   sbatch --job-name=c2_<slug> slurm/run_model.sbatch <slug> [pack name, default c2]
# Never pass --mem on this cluster.
#SBATCH --partition=rtx30
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=2-00:00:00
#SBATCH --output=/home/MokhtariM/c2/logs/%x_%j.out
#SBATCH --error=/home/MokhtariM/c2/logs/%x_%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
SLUG="$1"
SERVER="$HOME/c1/llama.cpp/build/bin/llama-server"      # llama.cpp v1.0.0, CUDA 12.8, sm_86
MODELS="$HOME/lcp_models"                                 # the protocol's GGUF files, read only
PACKNAME="${2:-c2}"
PACK="$HOME/c2/data/packs/$PACKNAME.jsonl"
OUT="$HOME/c2/raw/$SLUG"
[ "$PACKNAME" = c2 ] || OUT="$HOME/c2/raw_$PACKNAME/$SLUG"
PORT=$((18000 + SLURM_JOB_ID % 1000))
export PATH=/usr/local/cuda-12.8/bin:$PATH LD_LIBRARY_PATH=/usr/local/cuda-12.8/lib64:${LD_LIBRARY_PATH:-}
mkdir -p "$OUT"
GGUF=$(python3 -c "import json,sys; print(json.load(open('config/models.json'))[sys.argv[1]]['gguf'])" "$SLUG")
# Llama 3.1 prints today's date in its template: pin it to the protocol's generation date (30 Oct 2026)
CHAT_KWARGS=$(python3 -c "
import json,sys; k=json.load(open('config/models.json'))[sys.argv[1]].get('chat_kwargs', {'enable_thinking': False})
k['date_string']='30 Oct 2026' if sys.argv[1].startswith('llama') else k.get('date_string')
print(json.dumps({a:b for a,b in k.items() if b is not None}))" "$SLUG")
echo "job=$SLURM_JOB_ID node=$(hostname) slug=$SLUG gguf=$GGUF kwargs=$CHAT_KWARGS start=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
"$SERVER" -m "$MODELS/$GGUF" --host 127.0.0.1 --port "$PORT" -ngl 99 -fa on -np 1 -c 3072 --seed 17 \
  --jinja --reasoning off --no-webui > "$OUT/server_$(date +%s).log" 2>&1 &
SP=$!
trap 'kill $SP 2>/dev/null || true; wait $SP 2>/dev/null || true' EXIT
for _ in $(seq 1 180); do curl -sf "http://127.0.0.1:$PORT/health" | grep -q ok && break; kill -0 $SP || exit 2; sleep 2; done
status=0
python3 -I vendor/run.py --url "http://127.0.0.1:$PORT" --model "$SLUG" --packs "$PACK" --out "$OUT" \
  --parallel 1 --determinism 200 --chat-kwargs "$CHAT_KWARGS" || status=$?
python3 -I vendor/score.py --url "http://127.0.0.1:$PORT" --model "$SLUG" --packs "$PACK" --out "$OUT" \
  --chat-kwargs "$CHAT_KWARGS" || status=$?
echo "end=$(date -Is) status=$status"
exit $status
