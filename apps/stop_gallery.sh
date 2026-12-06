#!/usr/bin/env bash
# Stop the Gallery lab started by apps/run_gallery.sh.
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PIDFILE="${ROOT}/apps/logs/field_gallery.pid"
if [ -f "$PIDFILE" ]; then
  pid="$(cat "$PIDFILE")"
  kill "$pid" 2>/dev/null && echo "[stop] field_gallery (pid ${pid})"
  rm -f "$PIDFILE"
else
  echo "[gone] field_gallery pid file not found"
fi
