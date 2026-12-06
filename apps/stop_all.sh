#!/usr/bin/env bash
# Stop labs launched by apps/run_all.sh.
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="${ROOT}/apps/logs"

for pidfile in "$LOG_DIR"/*.pid; do
  [ -e "$pidfile" ] || continue
  pid="$(cat "$pidfile")"
  name="$(basename "$pidfile" .pid)"
  if kill -0 "$pid" 2>/dev/null; then
    kill "$pid" 2>/dev/null && echo "[stop] ${name} (pid ${pid})"
  else
    echo "[gone] ${name} (pid ${pid})"
  fi
  rm -f "$pidfile"
done
