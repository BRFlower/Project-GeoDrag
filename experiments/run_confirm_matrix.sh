#!/usr/bin/env bash
# Confirm the tuned configuration on the held-out multi-handle cases.
#
# The tuning subset picked `exp_fusion_p2`. We also keep `exp_fusion_depth_l2`
# as a depth-gate reference, and `exp_absolute` as the paper baseline.
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-/root/miniconda3/envs/geodrag/bin/python}"
CASE_LIST="${CASE_LIST:-experiments/confirm_cases.txt}"
BENCHMARK="${BENCHMARK:-datasets/DragBench}"
OUT_ROOT="${OUT_ROOT:-outputs_exp/confirm}"
LOG_ROOT="${OUT_ROOT}/logs"
DIFT_MODEL="${DIFT_MODEL:-local_pretrained_models/stable-diffusion-2-1}"
mkdir -p "$LOG_ROOT"

CONFIGS=(
  exp_absolute
  exp_fusion_p2
  exp_fusion_depth_l2
)

for cfg in "${CONFIGS[@]}"; do
  out="${OUT_ROOT}/${cfg}"
  log="${LOG_ROOT}/${cfg}.log"
  if [ -f "${out}/.done" ]; then
    echo "[$(date +%H:%M:%S)] skip ${cfg} (already done)"
    continue
  fi
  echo "[$(date +%H:%M:%S)] inference ${cfg} -> ${out}"
  if ! env -u PYTORCH_CUDA_ALLOC_CONF \
      "$PYTHON" experiments/run_subset.py \
      --benchmark_path "$BENCHMARK" \
      --cfg_file_name "configs/${cfg}.yaml" \
      --output "$out" \
      --case_list "$CASE_LIST" >"$log" 2>&1; then
    echo "[$(date +%H:%M:%S)] INFERENCE FAILED: ${cfg} (see ${log})"
    exit 1
  fi
  echo "[$(date +%H:%M:%S)] evaluate ${cfg}"
  if ! env -u PYTORCH_CUDA_ALLOC_CONF DIFT_MODEL="$DIFT_MODEL" \
      "$PYTHON" -m evaluation benchmark --benchmark_result_path="$out" >>"$log" 2>&1; then
    echo "[$(date +%H:%M:%S)] EVALUATION FAILED: ${cfg} (see ${log})"
    exit 1
  fi
  touch "${out}/.done"
  echo "[$(date +%H:%M:%S)] done ${cfg}"
done

echo "[$(date +%H:%M:%S)] all confirm configs finished"
