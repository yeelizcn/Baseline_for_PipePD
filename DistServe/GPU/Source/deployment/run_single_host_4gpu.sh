#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT_DIR"
if [ -f "${HOME}/venvs-distserve/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "${HOME}/venvs-distserve/bin/activate"
fi
NODE_IP="${NODE_IP:?Set NODE_IP to the host address}"
RAY_HEAD="${RAY_HEAD:-${NODE_IP}:6379}"
MODEL_REVISION="a09a35458c702b33eeacc393d103063234e8bc28"
MODEL_PATH="${MODEL_PATH:-${HOME}/models/Qwen2.5-7B-Instruct/snapshots/${MODEL_REVISION}}"
CONFIG_PATH="${CONFIG_PATH:-deployment/single-host-4gpu.local.json}"
LOG_DIR="${LOG_DIR:-$ROOT_DIR/logs}"
INIT_METHOD="${INIT_METHOD:-tcp://${NODE_IP}:29501}"

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-11.8}"
export CUDACXX="${CUDACXX:-$CUDA_HOME/bin/nvcc}"
export PATH="$CUDA_HOME/bin:${HOME}/venvs-distserve/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${HOME}/venvs-distserve/lib/python3.10/site-packages/nvidia/nccl/lib:${LD_LIBRARY_PATH:-}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_SHM_DISABLE="${NCCL_SHM_DISABLE:-0}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export DISTSERVE_CACHE="${DISTSERVE_CACHE:-${HOME}/.cache/distserve}"
mkdir -p "$LOG_DIR"

die() { echo "ERROR: $*" >&2; exit 1; }

check_static_environment() {
  [ -f SwiftTransformer/build/lib/libst_pybinding.so ] || die "SwiftTransformer is not built"
  for file in config.json model.safetensors.index.json tokenizer_config.json tokenizer.json model-00001-of-00004.safetensors model-00004-of-00004.safetensors; do
    [ -f "$MODEL_PATH/$file" ] || die "Missing model file $MODEL_PATH/$file"
  done
  command -v ray >/dev/null || die "ray is unavailable"
  python -c 'import distserve, torch, transformers; assert torch.cuda.is_available(); assert torch.cuda.device_count() >= 4' || die "Python/CUDA check failed"
  for gpu in 0 1 2 3; do
    name=$(nvidia-smi -i "$gpu" --query-gpu=name --format=csv,noheader)
    echo "GPU $gpu: $name"
    echo "$name" | grep -q 'RTX 3090' || die "GPU $gpu is not an RTX 3090"
  done
}

ray_roles_ready() {
  python - "$RAY_HEAD" <<'PY'
import sys
import ray
try:
    ray.init(address=sys.argv[1], logging_level="ERROR")
    resources = [n["Resources"] for n in ray.nodes() if n["Alive"]]
    ok = len(resources) == 2 and any(r.get("distserve_prefill", 0) >= 1 for r in resources) and any(r.get("distserve_decode", 0) >= 1 for r in resources)
    ray.shutdown()
    raise SystemExit(0 if ok else 1)
except Exception:
    raise SystemExit(1)
PY
}

start_ray_roles() {
  GPU_IDS=0,1 NODE_IP="$NODE_IP" ROLE=prefill RAY_PORT=6379 RAY_TEMP_DIR=/tmp/distserve-ray-prefill \
    RAY_NODE_MANAGER_PORT=20001 RAY_OBJECT_MANAGER_PORT=20002 RAY_RUNTIME_ENV_AGENT_PORT=20003 \
    RAY_DASHBOARD_AGENT_GRPC_PORT=20004 RAY_DASHBOARD_AGENT_LISTEN_PORT=20005 \
    bash deployment/start_ray.sh >"$LOG_DIR/ray-prefill.log" 2>&1
  GPU_IDS=2,3 NODE_IP="$NODE_IP" ROLE=decode RAY_HEAD="$RAY_HEAD" RAY_TEMP_DIR=/tmp/distserve-ray-decode \
    RAY_NODE_MANAGER_PORT=20101 RAY_OBJECT_MANAGER_PORT=20102 RAY_RUNTIME_ENV_AGENT_PORT=20103 \
    RAY_DASHBOARD_AGENT_GRPC_PORT=20104 RAY_DASHBOARD_AGENT_LISTEN_PORT=20105 \
    bash deployment/start_ray.sh >"$LOG_DIR/ray-decode.log" 2>&1
}

write_config() {
  python - "$RAY_HEAD" "$MODEL_PATH" "$MODEL_REVISION" "$INIT_METHOD" "$CONFIG_PATH" <<'PY'
import json
import sys
from pathlib import Path
import ray

ray_address, model_path, revision, init_method, config_path = sys.argv[1:]
ray.init(address=ray_address, logging_level="ERROR")
nodes = [n for n in ray.nodes() if n["Alive"]]
prefill = next(n for n in nodes if n["Resources"].get("distserve_prefill", 0) >= 1)
decode = next(n for n in nodes if n["Resources"].get("distserve_decode", 0) >= 1)
config = {
    "model_id": "Qwen/Qwen2.5-7B-Instruct",
    "revision": revision,
    "model_path": model_path,
    "ray_address": ray_address,
    "cross_node": {
        "prefill_node_id": prefill["NodeID"],
        "decode_node_id": decode["NodeID"],
        "prefill_resource": "distserve_prefill",
        "decode_resource": "distserve_decode",
        "gpu_model": "RTX 3090",
        "init_method": init_method,
        "timeout_s": 180,
    },
    "max_tokens": 32,
    "max_context": 2048,
}
Path(config_path).write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
ray.shutdown()
PY
}

check_static_environment
if ! ray_roles_ready; then
  start_ray_roles
  sleep 5
fi
ray_roles_ready || die "Ray roles are not ready. Inspect $LOG_DIR/ray-prefill.log and ray-decode.log"
write_config
python -m deployment.run_smoke "$CONFIG_PATH" --prompt "用一句话介绍北京。" \
  2>&1 | tee "$LOG_DIR/smoke-$(date +%Y%m%d-%H%M%S).log"
