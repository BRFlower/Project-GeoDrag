#!/usr/bin/env bash
# Full DragBench (205 cases) run for the tuned fusion configuration.
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-/root/miniconda3/envs/geodrag/bin/python}"
CFG="${CFG:-configs/exp_fusion_p2.yaml}"
OUT="${OUT:-outputs_exp/full_fusion_p2}"
LOG_ROOT="${OUT}/logs"
DIFT_MODEL="${DIFT_MODEL:-local_pretrained_models/stable-diffusion-2-1}"
mkdir -p "$LOG_ROOT"

echo "[$(date +%H:%M:%S)] full inference -> ${OUT}"
env -u PYTORCH_CUDA_ALLOC_CONF \
  "$PYTHON" inference_dragbench.py \
  -c "$CFG" \
  -b datasets/DragBench \
  -o "$OUT" >"${LOG_ROOT}/inference.log" 2>&1

echo "[$(date +%H:%M:%S)] full evaluation"
env -u PYTORCH_CUDA_ALLOC_CONF DIFT_MODEL="$DIFT_MODEL" \
  "$PYTHON" -m evaluation benchmark --benchmark_result_path="$OUT" \
  >"${LOG_ROOT}/evaluation.log" 2>&1

echo "[$(date +%H:%M:%S)] done"
