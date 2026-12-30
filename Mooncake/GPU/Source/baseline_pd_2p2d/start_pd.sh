#!/usr/bin/env bash
set -euo pipefail

BASE_DIR=${BASE_DIR:-/workspace}
MODEL_PATH=${MODEL_PATH:-/models/Qwen2.5-7B-Instruct-snapshot}
SERVED_MODEL=${SERVED_MODEL:-Qwen/Qwen2.5-7B-Instruct}
LOG_DIR="$BASE_DIR/logs"
PID_DIR="$BASE_DIR/pids"
CONFIG_PATH="$BASE_DIR/scripts/mooncake.json"

mkdir -p "$LOG_DIR" "$PID_DIR"

if [[ ! -f "$MODEL_PATH/config.json" ]]; then
  echo "Model snapshot not found: $MODEL_PATH" >&2
  exit 1
fi

for name in metadata prefill decode proxy; do
  pid_file="$PID_DIR/$name.pid"
  if [[ -s "$pid_file" ]] && kill -0 "$(cat "$pid_file")" 2>/dev/null; then
    echo "$name is already running with PID $(cat "$pid_file")" >&2
    exit 1
  fi
done

export VLLM_USE_V1=0
export VLLM_LOGGING_LEVEL=DEBUG
export MOONCAKE_CONFIG_PATH="$CONFIG_PATH"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export NCCL_DEBUG=INFO
export NCCL_SOCKET_IFNAME=lo

common_args=(
  --model "$MODEL_PATH"
  --served-model-name "$SERVED_MODEL"
  --tensor-parallel-size 2
  --dtype half
  --max-model-len 2048
  --max-num-batched-tokens 2048
  --max-num-seqs 8
  --gpu-memory-utilization 0.70
  --enforce-eager
  --disable-log-requests
)

nohup setsid python3 -m mooncake.http_metadata_server \
  --host 127.0.0.1 --port 8080 \
  >"$LOG_DIR/metadata.log" 2>&1 &
echo $! >"$PID_DIR/metadata.pid"

metadata_ready=false
for _ in $(seq 1 30); do
  if ! kill -0 "$(cat "$PID_DIR/metadata.pid")" 2>/dev/null; then
    echo "Mooncake HTTP metadata server exited before becoming ready" >&2
    tail -n 80 "$LOG_DIR/metadata.log" >&2 || true
    exit 1
  fi
  if curl -sS -o /dev/null "http://127.0.0.1:8080/metadata?key=health"; then
    metadata_ready=true
    break
  fi
  sleep 1
done
if [[ "$metadata_ready" != true ]]; then
  echo "Timed out waiting for Mooncake HTTP metadata server" >&2
  exit 1
fi

nohup setsid env CUDA_VISIBLE_DEVICES=0,1 \
  python3 -m vllm.entrypoints.openai.api_server \
  "${common_args[@]}" \
  --host 127.0.0.1 --port 8010 \
  --kv-transfer-config '{"kv_connector":"MooncakeConnector","kv_role":"kv_producer","kv_rank":0,"kv_parallel_size":2,"kv_buffer_size":1000000000,"kv_buffer_device":"cuda"}' \
  >"$LOG_DIR/prefill.log" 2>&1 &
echo $! >"$PID_DIR/prefill.pid"

sleep 3

nohup setsid env CUDA_VISIBLE_DEVICES=2,3 \
  python3 -m vllm.entrypoints.openai.api_server \
  "${common_args[@]}" \
  --host 127.0.0.1 --port 8020 \
  --kv-transfer-config '{"kv_connector":"MooncakeConnector","kv_role":"kv_consumer","kv_rank":1,"kv_parallel_size":2,"kv_buffer_size":1000000000,"kv_buffer_device":"cuda"}' \
  >"$LOG_DIR/decode.log" 2>&1 &
echo $! >"$PID_DIR/decode.pid"

wait_for_service() {
  local name=$1
  local port=$2
  local pid_file=$3
  for _ in $(seq 1 240); do
    if ! kill -0 "$(cat "$pid_file")" 2>/dev/null; then
      echo "$name exited before becoming ready" >&2
      tail -n 120 "$LOG_DIR/$name.log" >&2 || true
      return 1
    fi
    if curl -fsS "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
      echo "$name ready on port $port"
      return 0
    fi
    sleep 2
  done
  echo "Timed out waiting for $name on port $port" >&2
  return 1
}

wait_for_service prefill 8010 "$PID_DIR/prefill.pid"
wait_for_service decode 8020 "$PID_DIR/decode.pid"

nohup setsid python3 "$BASE_DIR/scripts/pd_proxy.py" \
  --host 127.0.0.1 --port 8000 \
  --prefill http://127.0.0.1:8010 \
  --decode http://127.0.0.1:8020 \
  >"$LOG_DIR/proxy.log" 2>&1 &
echo $! >"$PID_DIR/proxy.pid"

wait_for_service proxy 8000 "$PID_DIR/proxy.pid"
echo "Mooncake 2P+2D endpoint: http://127.0.0.1:8000"
