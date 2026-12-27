#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [ "$#" -ne 3 ]; then
  echo "Usage: bash launch_ablation.sh RUN GPU smoke|train-valid|seal-test|test" >&2
  exit 2
fi
RUN="$1"; GPU="$2"; PHASE="$3"
case "$PHASE" in smoke|train-valid|seal-test|test) ;; *) echo "Invalid phase" >&2;exit 2;; esac
export CUDA_VISIBLE_DEVICES="$GPU"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
exec python -u run_ablation.py "$PHASE" "$RUN"
