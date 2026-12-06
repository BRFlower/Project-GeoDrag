#!/usr/bin/env bash
# Launch only the all-in-one Gallery lab (port 7866).
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-/root/miniconda3/envs/geodrag/bin/python}"
PORT="${GRADIO_SERVER_PORT:-7866}"
LOG_DIR="${ROOT}/apps/logs"
mkdir -p "$LOG_DIR"
PIDFILE="${LOG_DIR}/field_gallery.pid"
LOG="${LOG_DIR}/field_gallery.log"

if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  echo "[skip] field_gallery already running on ${PORT} (pid $(cat "$PIDFILE"))"
  exit 0
fi

env -u PYTORCH_CUDA_ALLOC_CONF GRADIO_SERVER_PORT="$PORT" \
  nohup "$PYTHON" apps/field_gallery_app.py >"$LOG" 2>&1 &
echo $! >"$PIDFILE"
echo "[start] field_gallery on port ${PORT} (pid $(cat "$PIDFILE"), log ${LOG})"
echo "Open: http://127.0.0.1:${PORT}/"
