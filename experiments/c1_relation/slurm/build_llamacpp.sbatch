#!/bin/bash
# Build llama.cpp (tag in $TAG) with CUDA 12.8 for the 3090 (sm_86) into ~/c1/llama.cpp, for H1d.
#SBATCH --job-name=c1_llamacpp
#SBATCH --partition=rtx30
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=0-01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail
cd "$HOME/c1"
[ -d llama.cpp ] || git clone --depth 1 --branch "$TAG" https://github.com/ggml-org/llama.cpp llama.cpp
export PATH=/usr/local/cuda-12.8/bin:$PATH
cmake -S llama.cpp -B llama.cpp/build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build llama.cpp/build --target llama-server -j 16
llama.cpp/build/bin/llama-server --version
