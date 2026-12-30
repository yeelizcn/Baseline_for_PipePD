#!/usr/bin/env bash
set -euo pipefail
# Start one dedicated Ray node process for one stage.  For the single-host
# single-host RTX 3090 setup, run this script twice in the same shell host with
# GPU_IDS=0,1 ROLE=prefill and GPU_IDS=2,3 ROLE=decode.  Separate temp and
# service ports allow both Ray nodes to coexist on the host.
: "${GPU_IDS:?Set exactly two allocated physical GPU IDs}"
: "${NODE_IP:?Set this node address}"
: "${ROLE:?Set prefill or decode}"
case "$ROLE" in
  prefill|decode) ;;
  *) echo "ROLE must be prefill or decode" >&2; exit 2 ;;
esac
GPU_MODEL_PATTERN="${GPU_MODEL_PATTERN:-RTX 3090}"
ROLE_RESOURCE="${ROLE_RESOURCE:-distserve_${ROLE}}"
export CUDA_VISIBLE_DEVICES="$GPU_IDS"
export GPU_MODEL_PATTERN
# This host reports PCIe PIX/NODE topology but `nvidia-smi topo -p2p p`
# reports NS for the available GPU pairs.  Disable the unusable CUDA P2P
# path and keep shared-memory transport enabled.  Set NCCL_P2P_DISABLE=0
# explicitly only after a later NCCL test proves P2P works on this host.
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_SHM_DISABLE="${NCCL_SHM_DISABLE:-0}"
python - <<'PY'
import os, subprocess
ids = os.environ['GPU_IDS'].split(',')
if len(ids)!=2 or len(set(ids))!=2: raise SystemExit('Exactly two distinct GPUs required')
if any(not item.isdigit() for item in ids): raise SystemExit('GPU_IDS must contain physical numeric IDs')
expected=os.environ['GPU_MODEL_PATTERN']
for gpu in ids:
    name=subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=name','--format=csv,noheader'],text=True)
    if expected and expected not in name: raise SystemExit(f'Wrong GPU model on GPU {gpu}: {name.strip()}')
    busy=subprocess.check_output(['nvidia-smi','-i',gpu,'--query-compute-apps=pid','--format=csv,noheader'],text=True)
    if busy.strip(): raise SystemExit('Allocated GPU is already occupied')
PY
RESOURCE_JSON=$(printf '{"%s": 1}' "$ROLE_RESOURCE")
TEMP_DIR="${RAY_TEMP_DIR:-/tmp/distserve-ray-${ROLE}}"
RAY_COMMON=(--node-ip-address="$NODE_IP" --num-gpus=2 --resources="$RESOURCE_JSON" --temp-dir="$TEMP_DIR")
for env_name in RAY_NODE_MANAGER_PORT RAY_OBJECT_MANAGER_PORT RAY_RUNTIME_ENV_AGENT_PORT RAY_DASHBOARD_AGENT_GRPC_PORT RAY_DASHBOARD_AGENT_LISTEN_PORT; do
  if [ -n "${!env_name:-}" ]; then
    case "$env_name" in
      RAY_NODE_MANAGER_PORT) RAY_COMMON+=(--node-manager-port="${!env_name}") ;;
      RAY_OBJECT_MANAGER_PORT) RAY_COMMON+=(--object-manager-port="${!env_name}") ;;
      RAY_RUNTIME_ENV_AGENT_PORT) RAY_COMMON+=(--runtime-env-agent-port="${!env_name}") ;;
      RAY_DASHBOARD_AGENT_GRPC_PORT) RAY_COMMON+=(--dashboard-agent-grpc-port="${!env_name}") ;;
      RAY_DASHBOARD_AGENT_LISTEN_PORT) RAY_COMMON+=(--dashboard-agent-listen-port="${!env_name}") ;;
    esac
  fi
done
if [ "$ROLE" = prefill ]; then
  : "${RAY_PORT:?Set a free Ray head port}"
  ray start --head "${RAY_COMMON[@]}" --port="$RAY_PORT" --include-dashboard=false
else
  : "${RAY_HEAD:?Set head-address:port}"
  ray start --address="$RAY_HEAD" "${RAY_COMMON[@]}"
fi
