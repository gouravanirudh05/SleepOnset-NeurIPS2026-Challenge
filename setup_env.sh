#!/usr/bin/env bash
# One-time environment + data setup for Track 03 (Sleep Onset).
# Usage: bash setup_env.sh [--gpu]
set -euo pipefail
GPU_FLAG="${1:-}"
ENV=neural-interfaces26
REPO="$(cd "$(dirname "$0")" && pwd)"
# Prepared data lives outside the git repo.
export BENCHOPT_DATA_HOME="${BENCHOPT_DATA_HOME:-$REPO/../data}"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda env list | grep -q "^$ENV " || conda create -n "$ENV" python=3.12 pip -y
conda activate "$ENV"
python -m pip install -U "benchopt>=1.10" awscli  # awscli: fast Sleep-EDF S3 mirror

cd "$REPO"
benchopt install . --config starter.yml -y $GPU_FLAG
benchopt install . --config training.yml -s EEGNet -s REVE -y $GPU_FLAG

# Download Sleep-EDF (~7 GB) and cache the extracted windows.
benchopt prepare . --config training.yml
