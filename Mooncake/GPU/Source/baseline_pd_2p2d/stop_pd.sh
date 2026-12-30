#!/usr/bin/env bash
set -euo pipefail

BASE_DIR=${BASE_DIR:-/workspace}
PID_DIR="$BASE_DIR/pids"

collect_process_tree() {
  local parent=$1
  local child
  while read -r child; do
    [[ -n "$child" ]] || continue
    collect_process_tree "$child"
  done < <(pgrep -P "$parent" 2>/dev/null || true)
  echo "$parent"
}

for name in proxy decode prefill metadata; do
  pid_file="$PID_DIR/$name.pid"
  if [[ ! -s "$pid_file" ]]; then
    continue
  fi
  pid=$(cat "$pid_file")
  if kill -0 "$pid" 2>/dev/null; then
    pgid=$(ps -o pgid= -p "$pid" | tr -d ' ')
    target="$pid"
    if [[ "$pgid" == "$pid" ]]; then
      target="-$pid"
      kill -- "$target"
    else
      mapfile -t process_tree < <(collect_process_tree "$pid")
      kill "${process_tree[@]}" 2>/dev/null || true
    fi
    for _ in $(seq 1 30); do
      kill -0 "$pid" 2>/dev/null || break
      sleep 1
    done
    if kill -0 "$pid" 2>/dev/null; then
      if [[ "$target" == "-$pid" ]]; then
        kill -9 -- "$target"
      else
        for member in "${process_tree[@]}"; do
          kill -0 "$member" 2>/dev/null && kill -9 "$member" || true
        done
      fi
    fi
  fi
  rm -f "$pid_file"
done
