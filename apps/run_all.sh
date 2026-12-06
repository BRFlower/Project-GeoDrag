#!/usr/bin/env bash
# Launch the field-visualization labs (7861–7864) and the full generation app
# (7865). Use START_GENERATION=0 to skip the diffusion app.
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-/root/miniconda3/envs/geodrag/bin/python}"
START_GENERATION="${START_GENERATION:-1}"
LOG_DIR="${ROOT}/apps/logs"
mkdir -p "$LOG_DIR"

start_one() {
  local name="$1" port="$2" script="$3"
  local log="${LOG_DIR}/${name}.log"
  local pidfile="${LOG_DIR}/${name}.pid"
  if [ -f "$pidfile" ] && kill -0 "$(cat "$pidfile")" 2>/dev/null; then
    echo "[skip] ${name} already running on ${port} (pid $(cat "$pidfile"))"
    return
  fi
  env -u PYTORCH_CUDA_ALLOC_CONF GRADIO_SERVER_PORT="$port" \
    nohup "$PYTHON" "$script" >"$log" 2>&1 &
  echo $! >"$pidfile"
  echo "[start] ${name} on port ${port} (pid $(cat "$pidfile"), log ${log})"
}

start_one field_heatmap   7861 apps/field_heatmap_app.py
start_one field_hsv       7862 apps/field_hsv_app.py
start_one field_ownership 7863 apps/field_ownership_app.py
start_one field_compare   7864 apps/field_compare_app.py
start_one field_gallery   7866 apps/field_gallery_app.py

if [ "$START_GENERATION" = "1" ]; then
  start_one generate_app 7865 app.py
else
  echo "[skip] full generation app (START_GENERATION=0)"
fi

echo
echo "Field labs:  http://127.0.0.1:7861/  7862/  7863/  7864/  7866/"
if [ "$START_GENERATION" = "1" ]; then
  echo "Generation:  http://127.0.0.1:7865/  (first page load downloads/loads models)"
fi
echo "Stop with:   bash apps/stop_all.sh"
